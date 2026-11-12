import pytest
import yaml

from ml.config import DEFAULT_CONFIG_PATH, load_config


@pytest.fixture
def config_data():
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def config_file(tmp_path, config_data):
    path = tmp_path / "configuration" / "custom.yaml"
    path.parent.mkdir()
    config_data["dataset_path"] = "../dataset"
    path.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    return path


def test_defaults_are_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    root = DEFAULT_CONFIG_PATH.parent.parent
    assert config.dataset_path == root.parent / "dataset"
    assert config.models_dir == root / "models"
    assert config.runs_dir == root / "runs"
    assert config.results_dir == root / "results"
    assert config.model == "mobilenetv2"
    assert config.image_size == (224, 224)
    assert config.batch_size == 32
    assert config.epochs == 30
    assert config.seed == 42
    assert config.learning_rate == 0.001
    assert config.confidence_threshold == 0.6
    assert config.early_stopping_patience == 5
    assert config.augmentation.rotation_range == 20
    assert config.augmentation.width_shift_range == 0.1
    assert config.augmentation.height_shift_range == 0.1
    assert config.augmentation.horizontal_flip is True


@pytest.mark.parametrize("relative", [False, True])
def test_explicit_config_paths_resolve_from_config_directory(
    config_file, tmp_path, monkeypatch, relative
):
    monkeypatch.chdir(tmp_path)
    argument = config_file.relative_to(tmp_path) if relative else config_file
    config = load_config(argument)
    assert config.dataset_path == tmp_path / "dataset"
    assert config.models_dir == tmp_path / "models"
    assert config.runs_dir == tmp_path / "runs"
    assert config.results_dir == tmp_path / "results"
    assert not config.dataset_path.exists()
    assert not config.models_dir.exists()
    assert not config.runs_dir.exists()
    assert not config.results_dir.exists()


def test_absolute_dataset_path_is_preserved(config_file, config_data, tmp_path):
    config_data["dataset_path"] = str(tmp_path / "separate-dataset")
    config_data["model"] = "mobilenetv2"
    config_data["early_stopping_patience"] = 0
    config_data["seed"] = 0
    config_file.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    config = load_config(config_file)
    assert config.dataset_path == tmp_path / "separate-dataset"
    assert config.model == "mobilenetv2"
    assert config.early_stopping_patience == 0
    assert config.seed == 0


@pytest.mark.parametrize("value", [None, [], "config", 42, {1: "value"}])
def test_rejects_non_mapping_config(config_file, value):
    config_file.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping with string keys"):
        load_config(config_file)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_path", ""),
        ("models_dir", "   "),
        ("runs_dir", None),
        ("results_dir", 12),
        ("dataset_path", "bad\0path"),
        ("model", "resnet"),
        ("model", []),
        ("image_size", 224),
        ("image_size", [224]),
        ("image_size", [224, 224, 3]),
        ("image_size", [0, 224]),
        ("image_size", [224, 1.5]),
        ("image_size", [True, 224]),
        ("batch_size", 0),
        ("batch_size", True),
        ("epochs", -1),
        ("epochs", "30"),
        ("seed", -1),
        ("seed", 4.2),
        ("learning_rate", 0),
        ("learning_rate", -0.001),
        ("learning_rate", True),
        ("learning_rate", "0.001"),
        ("learning_rate", float("inf")),
        ("learning_rate", float("nan")),
        ("confidence_threshold", -0.1),
        ("confidence_threshold", 1.1),
        ("confidence_threshold", False),
        ("early_stopping_patience", -1),
        ("early_stopping_patience", 1.5),
        ("augmentation", []),
    ],
)
def test_rejects_invalid_values(config_file, config_data, field, value):
    config_data[field] = value
    config_file.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_config(config_file)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rotation_range", -1),
        ("rotation_range", 361),
        ("width_shift_range", -0.1),
        ("width_shift_range", 1.1),
        ("height_shift_range", "0.1"),
        ("height_shift_range", float("nan")),
        ("horizontal_flip", "true"),
        ("horizontal_flip", 1),
    ],
)
def test_rejects_invalid_augmentation(config_file, config_data, field, value):
    config_data["augmentation"][field] = value
    config_file.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_config(config_file)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("unknown", [False, True])
def test_rejects_missing_and_unknown_fields(config_file, config_data, nested, unknown):
    target = config_data["augmentation"] if nested else config_data
    if unknown:
        target["typo"] = 1
    else:
        del target["horizontal_flip" if nested else "dataset_path"]
    config_file.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields" if unknown else "missing fields"):
        load_config(config_file)


def test_rejects_malformed_yaml(config_file):
    config_file.write_text("image_size: [", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read configuration"):
        load_config(config_file)


def test_rejects_missing_config(tmp_path):
    with pytest.raises(ValueError, match="Cannot read configuration"):
        load_config(tmp_path / "missing.yaml")
