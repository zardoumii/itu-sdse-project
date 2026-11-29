// CI/CD pipeline for the vial defect classifier.
//
// Functions here are called from GitHub Actions to test, train, build and
// deploy the model.

package main

import (
	"context"
	"fmt"
	"strings"

	"dagger/pipeline/internal/dagger"
)

// Python version used across the pipeline; matches .python-version.
const pythonImage = "python:3.13-slim"

// CPU-only PyTorch wheels: the CUDA build from PyPI is several GB and CI has
// no GPU.
const torchCPUIndex = "https://download.pytorch.org/whl/cpu"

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
