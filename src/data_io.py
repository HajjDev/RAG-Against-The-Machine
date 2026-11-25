"""Reading and writing the JSON files exchanged between the stages."""

from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


def load_json_model(path: Path, model: Type[ModelT]) -> ModelT:
    """Read a JSON file and validate it against a pydantic model.

    Args:
        path: File to read.
        model: Model the content must follow.

    Returns:
        The validated content.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON or does not match the
            model.
    """
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    with open(path, encoding="utf-8") as file:
        content = file.read()
    try:
        return model.model_validate_json(content)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        detail = f"{first['msg']} at '{where}'" if where else first["msg"]
        raise ValueError(
            f"{path} is not a valid {model.__name__} file: {detail}"
        ) from None


def save_json_model(data: BaseModel, path: Path) -> None:
    """Write a pydantic model to a JSON file, creating parent directories.

    Args:
        data: Content to write.
        path: Destination file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(data.model_dump_json(indent=2))
