# mlflow-triton — MLflow Plugin for NVIDIA Triton Inference Server

Log a trained scikit-learn, PyTorch, or Hugging Face Transformers model to MLflow
together with a portable NVIDIA Triton Inference Server model repository
(`config.pbtxt`, `model.py`, per-version `requirements.txt`, and sample HTTP request).

> Intended for demos and proofs of concept. Before production use, an ML engineer
> must review, validate and optimize the generated serving implementation.

## Installation

```bash
pip install mlflow-triton
```

Requires Python 3.10+ and MLflow >=3.14,<4. Install your model's framework and
other dependencies separately. Configure your MLflow tracking URI and experiment
before logging if you use a remote server.

## Log your trained model

Pass an already-trained model and a representative prediction input. These
examples assume the model and input variables already exist.
For a complete runnable example, see [quickstart.py](https://github.com/ai-lab-tech/mlflow-plugin/blob/main/examples/quickstart.py).
You can also [run the example in Google Colab](https://colab.research.google.com/github/ai-lab-tech/mlflow-plugin/blob/main/examples/quickstart_colab.ipynb),
including installation and a listing of the generated Triton artifact paths.

### scikit-learn

```python
from mlflow_triton import sklearn

info = sklearn.log_model(
    fitted_pipeline,
    name="classifier",
    input_example=example_dataframe,
    device="cpu",  # Serving target; CPU is the default
    registered_model_name="classifier",  # Optional: create a Registry version
)
print(info.model_uri)
```

Include preprocessing in the fitted estimator or `Pipeline`.

### PyTorch

```python
from mlflow_triton import pytorch

info = pytorch.log_model(
    loaded_model.eval(),
    name="network",
    input_example=example_numpy_array,
    device="cpu",  # Select CPU serving and automatic CPU Torch wheels
)
```

Pass an instantiated `torch.nn.Module` with trained weights loaded and all
submodules in evaluation mode. For GPU serving, add `device="gpu"`.
If your model needs custom architecture code or dependencies, supply them with
`code_paths=["inference_architecture"]` and
`pip_requirements="requirements-serving.txt"`, replacing these paths with your own.

### Hugging Face Transformers

```python
from mlflow_triton import transformers

info = transformers.log_model(
    loaded_generation_pipeline,
    name="text_generator",
    input_example=["Explain what a model signature describes."],
    task="text-generation",
    device="cpu",  # Use "gpu" for GPU serving
    model_config={"max_new_tokens": 32, "do_sample": False},
)
```

Pass a supported pipeline or a component dictionary such as
`{"model": model, "tokenizer": tokenizer}`, including the task's processor assets.
Use `model_config` for prediction settings.

All three calls return MLflow `ModelInfo`. The model and generated Triton files
are stored at `info.model_uri`; no additional save or load call is needed.
`info.registered_model_version` identifies the Registry version when requested.
Logging does not start Triton or deploy a service.

## Log an already-prepared serving repository

Use `from mlflow_triton import serving` and `serving.log_model(...)` to publish
a prepared Triton repository with explicit source and engineering-predecessor
lineage. This API requires the `serving` extra and a durable publication receipt
database. See [Prepared serving models](SERVING.md) for setup, arguments and
timeout recovery. Existing framework-wrapper version rules below are unchanged.

## Register a model

Both registration paths below create a new MLflow Registry version on every
call and apply the same [Registry and Triton version rules](#registry-and-triton-versions).
They work with the sklearn, PyTorch, and Transformers wrappers.

### Register while logging

Pass `registered_model_name` to log and register the trained model in one call:

```python
from mlflow_triton import sklearn

info = sklearn.log_model(
    fitted_pipeline,
    name="classifier",
    input_example=X_sample,
    registered_model_name="classifier",
)
print(info.model_uri)
print(info.registered_model_version)
```

The return value is MLflow `ModelInfo`. Without `registered_model_name`, logging
stores a model without registering it.

### Register a model after training

Log model candidates first, then register the selected one with the plugin's
`register_model()`:

```python
from mlflow_triton import register_model, sklearn

info = sklearn.log_model(
    fitted_pipeline,
    name="classifier",
    input_example=X_sample,
)
version = register_model(info.model_uri, "classifier")
print(version.version)  # MLflow Registry version, not the Triton directory number
```

The return value is MLflow `ModelVersion`. Arguments are `model_uri`, `name`,
`await_registration_for=300`, and optional keyword-only `tags`. Models without
a Triton flavor use standard MLflow registration. Source references support
logged-model IDs, Registry versions/aliases, and run URIs. The selected source
artifacts are copied without loading or retraining the model. Earlier source
Triton versions and predecessor weights are not downloaded or copied.

For a fresh, unregistered training output, this separate registration step
renumbers its serving directory before registering it, retaining its model ID
and source run. This requires artifact deletion support and permission to
remove the old numbered directory. If the source is already registered
elsewhere, a new logged snapshot is created instead, so existing Registry
references keep their original native weights. Registration while logging
prepares the directory number before upload and does not require this deletion.

Use **`mlflow_triton.register_model`** for these Triton version rules.
MLflow's own `mlflow.register_model()` and **Register Model in the UI** create
Registry versions without running the plugin's config comparison or incrementing
Triton numbers. This package does not install a server-side registration hook.

### Registry and Triton versions

These rules apply to **both** `log_model(..., registered_model_name="classifier")`
and `mlflow_triton.register_model(model_uri, "classifier")`.
Every registration creates a **new MLflow Registry version** with its own native
weights. Compatible versions share one growing Triton repository. Calls for one
registered name must run sequentially.

Starting with a new registered model:

- First registration: Registry version 1 with Triton directory `1/`.
- Matching `config.pbtxt`: Registry version 2 adds Triton directory `2/` to the
  shared repository; the next matching registration adds `3/`, and so on.
- Changed configuration: a new Registry version starts a separate Triton
  repository at `1/`. Registry versions and Triton numbers can then differ.

The first compatible model's Triton directory contains the complete history:

```text
First model's artifacts/model_repository/classifier/
├── config.pbtxt
├── 1/    # Run 1
└── 2/    # Run 2
```

Only the new numbered directory is appended there. The first model's native
weights and root `MLmodel` are never replaced, so MLflow Registry version 1 still
loads Run 1. New snapshots also retain their own serving copy. Their Triton
flavor records `repository_model_id`, pointing deployment to the shared location.

## Log API reference

Pass the model positionally or by the parameter name below. All other arguments
must be keyword arguments.

### Required arguments

| Module | Model parameter | `input_example` |
| --- | --- | --- |
| `sklearn` | `sk_model`: fitted estimator or Pipeline | DataFrame or NumPy array accepted by the model. Preserve column names, order and dtypes. |
| `pytorch` | `pytorch_model`: trained module in evaluation mode | NumPy array or named tensor input accepted by MLflow's PyTorch prediction interface. Match input dtype and dimensions. |
| `transformers` | `transformers_model`: pipeline or component dictionary | Task input accepted by MLflow's prediction interface, such as a list of strings or a DataFrame. |

`input_example` must be non-empty and is required even with an explicit signature.
It is prediction input, not a Triton HTTP request. Its values are saved in the
artifact and generated request files, so use non-sensitive examples.

### Choose CPU or GPU serving

Pass `device` directly to the framework's `log_model()` call. If omitted,
`device="cpu"` is used; the training machine's hardware does not select it.
For example, to package a PyTorch model for GPU serving:

```python
info = pytorch.log_model(
    loaded_model.eval(),
    name="network",
    input_example=example_numpy_array,
    device="gpu",
)
```

Use `device="cpu"` for CPU serving. PyTorch and Transformers support both targets;
scikit-learn supports CPU only. The setting controls the generated Triton instance
configuration and automatic Torch wheel selection. It does not move the supplied
model: the example prediction still runs on its existing device.

For automatic requirements, CPU serving selects pinned `+cpu` Torch wheels;
GPU serving excludes CPU-only builds but does not select a specific CUDA build.
Explicit `pip_requirements` or `conda_env` preserve your chosen dependencies.
See the Torch wheel-selection details below for wheel-source requirements.

### Common optional arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `name` | `"model"` | MLflow model name; also the Triton model name unless overridden. |
| `triton_model_name` | `None` | Override the Triton name. Start with an ASCII letter or `_`; remaining characters may also include digits and `-`. |
| `device` | `"cpu"` | Triton serving target: `"cpu"` or `"gpu"`. sklearn supports CPU only. Does not move the supplied model or select a GPU index. |
| `signature` | `None` | MLflow `ModelSignature` with input and output schemas. Inferred from the example and prediction when omitted; `False` is unsupported. |
| `validate_saved_model` | `False` | When `True`, reload the saved model on CPU for validation. See [validation](#validation-and-limitations). |
| `registered_model_name` | `None` | Create a Registry version on every call; use the latest version for Triton numbering. |
| `model_uri` | `None` | Explicit predecessor (`models:/<model_id>`, Registry version/alias, or `runs:/...`); cannot be combined with `registered_model_name`. |
| `await_registration_for` | `300` | Registration wait timeout in seconds. |
| `run_id` | `None` | Associate the model with an MLflow run; otherwise MLflow applies its default run behavior. |
| `metadata` | `None` | Model metadata dictionary. |
| `tags` | `None` | Logged-model tags dictionary. |
| `params` | `None` | Tracking parameters dictionary. For Transformers generation settings, use `model_config`. |

Use `name` for the logged model; `artifact_path` is unsupported.

### Automatic Triton versions

When `model_uri` is supplied, logging compares the generated
`config.pbtxt` with that model. Otherwise, `registered_model_name` selects the
latest version of that registered model.

Every call creates a **new MLflow model ID**. With `registered_model_name`,
every call also creates a **new Registry version**, even for identical models.

- Equal configuration: the new snapshot contains the next Triton directory
  (`2/`, `3/`, ...).
- Changed configuration, no predecessor, or no Triton flavor: start at `1/`.

Only predecessor metadata and `config.pbtxt` are downloaded. Earlier native
weights and serving directories are never replaced or copied into the new model.
Only its new numbered serving directory is also uploaded to the shared repository
at the first compatible model. The first model's Triton directory accumulates
compatible versions; later snapshots retain their own serving copy and point to
that shared repository.
Registry versions and Triton numbers can differ after configuration changes.
Without either history parameter, logging creates a new model at `1/`.

```python
info = mlflow_triton.sklearn.log_model(
    updated_model,
    input_example=X_sample,
    name="model",
    model_uri="models:/<model_id>",
)
```

An explicit predecessor's native weights stay unchanged; its shared Triton
repository gains the new version. Registration is optional. `model_uri` and
`registered_model_name` are mutually exclusive: supplying both raises `ValueError`
before model preparation or logging. Each Triton version carries its own serving
requirements at `<version>/requirements.txt`. Calls updating the same shared
repository must run sequentially. A matching predecessor must have a logged-model ID (MLflow 3).

See [model version updates](ADVANCED.md#model-version-updates) for the activity
diagram, configuration comparison, stored metadata, and concurrency details.

### Model saving options

Pass these options to the same `log_model()` call to include code, specify
dependencies or configure serialization.

| Argument | Framework | Default / purpose |
| --- | --- | --- |
| `code_paths` | All | `None`. Local inference-code files or directories to bundle. Preserve their importable package structure. |
| `pip_requirements` | All | `None`. Requirements list or file path; otherwise combines MLflow's framework defaults with dependencies observed during the example prediction. |
| `extra_pip_requirements` | All | `None`. Add dependencies to the default or inferred requirements. |
| `conda_env` | All | `None`. Environment dictionary or file path. Follow MLflow's restrictions on combining environment arguments. |
| `pyfunc_predict_fn` | sklearn | `"predict"`. Prediction method, for example `"predict_proba"`. Also determines the output used to infer the signature. |
| `serialization_format` | sklearn | Uses the installed MLflow version's default format. |
| `serialization_format` | PyTorch | `"pickle"`. Alternatives require MLflow support; use `validate_saved_model=True` to check reloading. |
| `pickle_module` | PyTorch | `None`. Python module used for serialization. |
| `task` | Transformers | `None`. Task such as `"text-generation"`; provide it if MLflow cannot infer the task. |
| `processor` | Transformers | `None`. Task-specific processor, when required. |
| `model_config` | Transformers | `None`. Prediction settings dictionary, such as `{"max_new_tokens": 32}`. |
| `save_pretrained` | Transformers | `True`. Must remain enabled to include local model and tokenizer assets. |
| `architecture_init_kwargs` | PyTorch, Transformers | `None`. Constructor settings recorded as documentation; not used to reconstruct the model. See the [architecture report](ADVANCED.md#inspect-model-architecture-without-loading-weights). |

Include custom dependencies explicitly: default logging skips automatic dependency
detection to avoid reloading weights. With `validate_saved_model=True`, MLflow's
dependency detection is enabled when no explicit environment is supplied.
`code_paths` bundles local code; requirement arguments record installable dependencies.

Additional saving options and version-specific defaults follow the installed
MLflow version's `mlflow.<framework>.save_model` API, which the library uses
internally to write model files. Options exclusive to MLflow's `log_model` are
not automatically supported.

## Validation and limitations

By default, logging runs an example prediction with your model on its current
device, infers or checks its signature, and validates the Triton input/output
mapping. Invalid inputs, unsupported schemas and failed predictions raise errors.

Set `validate_saved_model=True` to instead reload the saved artifact on CPU and
validate it. This requires memory for an additional model copy. The result is
recorded in `validation.json`. Test actual Triton serving and GPU execution separately.

- Serving uses Triton's Python backend and MLflow's prediction interface. PyTorch
  models are not automatically exported to a graph backend; streaming is unsupported.
- Preprocessing and postprocessing must be included in the supplied prediction
  interface. Custom architecture code must be bundled or installed.
- Supported schemas contain NumPy-compatible numeric/string tensors or required
  scalar DataFrame columns. Nested/object schemas, optional or datetime columns,
  and scalar tensors need a separate adapter.
- Generated configuration uses `max_batch_size: 0`. Supply an explicit signature
  for dynamic dimensions that cannot be inferred from the example.
- Sharded/device-mapped models and tasks unsupported by MLflow's prediction
  interface need a separate adapter.

## Generated Triton files

`log_model()` stores the generated Triton directory in the MLflow artifact store
alongside the native model. Inspect it through the MLflow artifact browser.

List the generated files in the artifact store without downloading them:

```python
from mlflow import MlflowClient

triton_path = info.flavors["triton"]["data"]
for artifact in MlflowClient().list_logged_model_artifacts(
    info.model_id, path=triton_path
):
    print(artifact.path, "directory" if artifact.is_dir else "file")
```

This lists the direct entries. The quickstart examples also walk subdirectories
to show the complete generated file list. Paths are relative to the logged model;
they are not local filesystem paths or direct S3 addresses.

Generated directory layout:

```text
<triton_model_name>/
  config.pbtxt
  request.json        # Or request.bin + request.headers for binary inputs
  validation.json
  1/
    requirements.txt
    model.py
    artifact/         # Self-contained MLflow model, code and assets
```

**For your Triton image, install only `<version>/requirements.txt`** (for
example, `2/requirements.txt` for Triton version 2). Each file contains that
version's complete recorded Python requirements, including MLflow used by the
backend; it is not a delta. The artifact-root `requirements.txt` belongs to the
native MLflow model and is not needed for Triton serving. Do not merge the files.

By default, dependencies are observed during the existing in-memory example
prediction, including packages referenced through already-imported modules and
cached callables. Only executed accesses and successful imports are observed;
names in an unexecuted training branch are not added. Shared package namespaces
are resolved to the distribution owning the observed module. Observed
distributions are pinned to their installed versions
and combined with MLflow's framework defaults; the backend's NumPy and pandas
dependencies are included too. This does not reload the model, copy weights, or
export the entire training environment. Installed packages with matching versions
can be reused in the Triton image. Captured requirements are written into each
Triton version's `<version>/requirements.txt`; compatible updates retain the
previous versions' files. `mlflow-triton-control` 0.4.6 already reads the file
selected by the logged model's `model_version`, including shared repositories.

Capture uses Python instruction tracing during this one prediction and adds CPU
overhead to packaging, not to the generated serving backend. Existing profilers
remain active. Capture is sample-based and runs on the prediction thread; it is
not a complete dependency lock. Add dependencies for unexercised paths, loading
or serialization-only code, opaque native code, or work in other threads/processes
with `extra_pip_requirements`.
Bundled local code still requires `code_paths`. Explicit `pip_requirements` and
`conda_env` bypass capture. With `validate_saved_model=True`, native MLflow
dependency inference applies instead, and may reload the model in a subprocess.

For `device="cpu"`, automatically generated serving requirements select the
CPU builds of exactly pinned `torch`, `torchvision`, and `torchaudio`, preserving
their public version numbers. For example:

```text
--find-links https://download.pytorch.org/whl/cpu/torch/
torch==2.14.1+cpu
```

The package-specific wheel source and `+cpu` pin prevent an ordinary
`pip install -r requirements.txt` from choosing a CUDA build. A compatible CPU
wheel must exist for the serving Python/platform; installation fails instead of
silently changing framework versions or falling back to a GPU build. Matching
installed CPU packages can be reused by pip. Explicit `pip_requirements`,
`conda_env`, and direct wheel URLs retain their specified builds. Automatic GPU
requirements preserve the public framework version and exclude the corresponding
`+cpu` build, so an installed CPU-only Torch is not reused merely because its
public version matches. Use explicit requirements to choose a particular CUDA
build. Native MLflow environment files remain unchanged.

Deployments through Triton Control need a backend supporting HTTP(S)
`--find-links` entries. Older backends accepting only PEP 508 package lines
reject these entries; update the backend before deploying generated CPU pins.

The serving `requirements.txt` is standalone: requirements and constraints from
MLflow's saved environment are combined into package requirements, without `-r`
or `-c` file references. Constraint-only packages become explicit serving
dependencies and will also be installed. Version restrictions and environment
markers and HTTP(S) `--find-links` sources are retained. Other unsupported pip
options or local file dependencies fail
packaging rather than producing an unusable deployment file. MLflow's native
environment files inside the saved artifact remain unchanged.
If MLflow is specified only conditionally, the serving file also requires
`mlflow>=3.14,<4` unconditionally. Applicable conditional version restrictions
still apply, so MLflow remains available on other serving Python versions too.

Install the recorded dependencies in a serving environment compatible with
Triton's Python backend. Logging stores two model copies so the Triton directory
can be deployed independently; allow enough disk space for both and temporary files.
MLflow's framework and `pyfunc` loaders remain usable for the logged model.

## Further documentation

- [Advanced serving guide](ADVANCED.md): validation details, device behavior,
  configuration mapping, architecture reports and resource requirements.
- [Examples and validation](https://github.com/ai-lab-tech/mlflow-plugin/blob/main/examples/README.md).
- [Send a generated request](https://github.com/ai-lab-tech/mlflow-plugin#send-an-example-request) after deploying your model to Triton.
- [Optional Triton Control deployment](https://github.com/ai-lab-tech/mlflow-plugin/blob/main/packages/mlflow-triton-control/README.md).
