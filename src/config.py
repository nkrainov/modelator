from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    base_url: str = "CHANGME"
    api_key: str = "CHANGME"
    model: str = "CHANGME"