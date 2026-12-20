from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    base_url: str = "CHANGEME"
    api_key: str = "CHANGEME"
    model: str = "CHANGEME"