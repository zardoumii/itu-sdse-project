// CI/CD pipeline for the vial defect classifier.
//
// Functions here are called from GitHub Actions to test, train, build and
// deploy the model.

package main

import (
	"context"
	"fmt"
	"strings"
	"time"

	"dagger/pipeline/internal/dagger"
)

// Python version used across the pipeline; matches .python-version.
const pythonImage = "python:3.13-slim"

// CPU-only PyTorch wheels: the CUDA build from PyPI is several GB and CI has
// no GPU.
const torchCPUIndex = "https://download.pytorch.org/whl/cpu"

// Azure CLI used to deploy to Azure Container Apps.
const azureCLIImage = "mcr.microsoft.com/azure-cli:2.93.0"

// fillSpec fills the placeholders in infra/azure/app.yaml and writes the
// result to /tmp/app.yaml.
const fillSpec = `
sed -e "s|__SUBSCRIPTION_ID__|$AZURE_SUBSCRIPTION_ID|g" \
    -e "s|__RESOURCE_GROUP__|$RESOURCE_GROUP|g" \
    -e "s|__ENVIRONMENT__|$ENVIRONMENT|g" \
    -e "s|__OWNER__|$OWNER|g" \
    -e "s|__TAG__|$TAG|g" \
    /spec/app.yaml > /tmp/app.yaml
if grep -q "__[A-Z_]*__" /tmp/app.yaml; then
  echo "Unfilled placeholders in app.yaml:" >&2
  grep -o "__[A-Z_]*__" /tmp/app.yaml >&2
  exit 1
fi
`

// deployApp logs in to Azure with a GitHub OIDC token, creates the container
// app (first deploy) or updates it, and prints its public URL.
const deployApp = `
az login --service-principal \
  --username "$AZURE_CLIENT_ID" \
  --tenant "$AZURE_TENANT_ID" \
  --federated-token "$AZURE_FEDERATED_TOKEN" \
  --output none
az account set --subscription "$AZURE_SUBSCRIPTION_ID"
az extension add --name containerapp --upgrade --only-show-errors

name=$(sed -n 's/^name: *//p' /tmp/app.yaml)
if az containerapp show --name "$name" --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  echo "Updating $name"
  az containerapp update --name "$name" --resource-group "$RESOURCE_GROUP" --yaml /tmp/app.yaml --output none
else
  echo "Creating $name"
  az containerapp create --name "$name" --resource-group "$RESOURCE_GROUP" --yaml /tmp/app.yaml --output none
fi

fqdn=$(az containerapp show --name "$name" --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn --output tsv)
echo "https://$fqdn"
`

type Pipeline struct{}

// PythonVersion prints the Python version available in the pipeline container.
func (m *Pipeline) PythonVersion(ctx context.Context) (string, error) {
	return dag.Container().
		From(pythonImage).
		WithExec([]string{"python", "--version"}).
		Stdout(ctx)
}

// Test installs the Python dependencies and runs pytest.
//
// Passes when no tests are collected yet (pytest exit code 5), so the
// pipeline stays green until the first tests are merged.
func (m *Pipeline) Test(
	ctx context.Context,
	// Project root
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "dagger", "notebooks", "data/images/raw", "artifacts", "mlflow-state", "models", "**/__pycache__", "**/.pytest_cache"]
	source *dagger.Directory,
) (string, error) {
	return pythonEnv(source).
		WithExec([]string{"sh", "-c", `
python -m pytest -v
status=$?
if [ "$status" -eq 5 ]; then
  echo "No tests collected yet"
  exit 0
fi
exit "$status"
`}).
		Stdout(ctx)
}

// Train trains the model and returns the exported production model
// (models/model).
//
// Runs the same steps as locally: pull the metadata with DVC, download the
// images, train, then select, promote and export the model. MLflow state
// starts empty in every run, so the new model is always promoted.
func (m *Pipeline) Train(
	// Project root
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "dagger", "notebooks", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models", "**/__pycache__", "**/.pytest_cache"]
	source *dagger.Directory,
) *dagger.Directory {
	return withData(pythonEnv(source)).
		WithExec([]string{"python", "-m", "src.training.data"}).
		WithExec([]string{"python", "-m", "src.training.run"}).
		WithExec([]string{"python", "-m", "src.deployment.run"}).
		Directory("models/model")
}

// Validate checks that an exported model classifies the held-out test images.
//
// Loads the model the way the serving container does and fails unless it
// returns one valid prediction and confidence per image. Accuracy is logged,
// not checked.
func (m *Pipeline) Validate(
	ctx context.Context,
	// Exported model, e.g. the output of train
	model *dagger.Directory,
	// Project root
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "dagger", "notebooks", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models", "**/__pycache__", "**/.pytest_cache"]
	source *dagger.Directory,
) (string, error) {
	return withData(pythonEnv(source)).
		WithDirectory("models/model", model).
		WithExec([]string{"python", "-m", "src.validation.validate"}).
		CombinedOutput(ctx)
}

// Build builds the model-serving image from docker/Dockerfile.model-serve
// with the exported model baked in.
//
// The build context holds only what the Dockerfile copies, so nothing else
// from the repository ends up in the image.
func (m *Pipeline) Build(
	// Exported model, e.g. the output of train
	model *dagger.Directory,
	// Project root
	// +defaultPath="/"
	// +ignore=["*", "!docker/Dockerfile.model-serve", "!requirements-serving.txt", "!src", "**/__pycache__"]
	source *dagger.Directory,
) *dagger.Container {
	return source.
		WithDirectory("models/model", model).
		DockerBuild(dagger.DirectoryDockerBuildOpts{
			Dockerfile: "docker/Dockerfile.model-serve",
		})
}

// Publish builds the model-serving image and pushes it to GitHub Container
// Registry as ghcr.io/<owner>/model-serve:<tag>. Returns the image reference
// with its digest.
func (m *Pipeline) Publish(
	ctx context.Context,
	// Exported model, e.g. the output of train
	model *dagger.Directory,
	// GitHub user or organisation that owns the image
	owner string,
	// Image tag, e.g. the commit SHA
	tag string,
	// User to log in to ghcr.io with
	username string,
	// Token with permission to write packages
	token *dagger.Secret,
	// Project root
	// +defaultPath="/"
	// +ignore=["*", "!docker/Dockerfile.model-serve", "!requirements-serving.txt", "!src", "**/__pycache__"]
	source *dagger.Directory,
) (string, error) {
	// Image names on ghcr.io must be lowercase
	ref := fmt.Sprintf("ghcr.io/%s/model-serve:%s", strings.ToLower(owner), tag)
	return m.Build(model, source).
		WithRegistryAuth("ghcr.io", username, token).
		Publish(ctx, ref)
}

// Deploy runs ghcr.io/<owner>/model-serve:<tag> on Azure Container Apps,
// using the spec in infra/azure/app.yaml. Returns the app's public URL.
//
// Logs in as the service principal with a GitHub OIDC token, so no Azure
// password is stored anywhere. With --dry-run it only prints the filled-in
// spec and needs no Azure credentials except the subscription ID.
func (m *Pipeline) Deploy(
	ctx context.Context,
	// GitHub user or organisation that owns the image
	owner string,
	// Image tag to deploy, e.g. the commit SHA
	tag string,
	// Azure subscription that holds the resource group
	subscriptionID *dagger.Secret,
	// Service principal (app registration) to log in as
	// +optional
	clientID *dagger.Secret,
	// Azure tenant of the service principal
	// +optional
	tenantID *dagger.Secret,
	// GitHub OIDC token issued for the audience api://AzureADTokenExchange
	// +optional
	federatedToken *dagger.Secret,
	// Resource group of the container app
	// +default="rg-mlops-itu"
	resourceGroup string,
	// Container Apps environment to run in
	// +default="cae-mlops-itu"
	environment string,
	// Print the filled-in spec instead of deploying
	// +optional
	dryRun bool,
	// Folder with app.yaml
	// +defaultPath="/infra/azure"
	spec *dagger.Directory,
) (string, error) {
	ctr := dag.Container().
		From(azureCLIImage).
		WithDirectory("/spec", spec).
		WithEnvVariable("OWNER", strings.ToLower(owner)).
		WithEnvVariable("TAG", tag).
		WithEnvVariable("RESOURCE_GROUP", resourceGroup).
		WithEnvVariable("ENVIRONMENT", environment).
		WithSecretVariable("AZURE_SUBSCRIPTION_ID", subscriptionID).
		WithExec([]string{"sh", "-euc", fillSpec})

	if dryRun {
		return ctr.File("/tmp/app.yaml").Contents(ctx)
	}
	if clientID == nil || tenantID == nil || federatedToken == nil {
		return "", fmt.Errorf("client-id, tenant-id and federated-token are needed to deploy")
	}

	return ctr.
		WithSecretVariable("AZURE_CLIENT_ID", clientID).
		WithSecretVariable("AZURE_TENANT_ID", tenantID).
		WithSecretVariable("AZURE_FEDERATED_TOKEN", federatedToken).
		// Always deploy, even if Dagger has run this exact step before
		WithEnvVariable("DEPLOYED_AT", time.Now().UTC().Format(time.RFC3339)).
		WithExec([]string{"sh", "-euc", deployApp}).
		Stdout(ctx)
}

// pythonEnv returns a Python container with requirements.txt installed and
// the project source at /app.
//
// requirements.txt is copied and installed before the rest of the source, so
// the install layer is reused when only code changes; pip downloads are kept
// in a cache volume across runs.
func pythonEnv(source *dagger.Directory) *dagger.Container {
	return dag.Container().
		From(pythonImage).
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip")).
		WithWorkdir("/app").
		WithFile("requirements.txt", source.File("requirements.txt")).
		WithExec([]string{
			"pip", "install",
			"--extra-index-url", torchCPUIndex,
			"-r", "requirements.txt",
		}).
		WithDirectory(".", source)
}

// withData pulls the metadata CSVs tracked with DVC.
func withData(ctr *dagger.Container) *dagger.Container {
	return ctr.
		// .git is not copied in, so tell DVC not to look for a git repository
		WithNewFile(".dvc/config.local", "[core]\n    no_scm = true\n").
		WithExec([]string{"dvc", "pull"})
}
