
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):

    # YouTube API
    youtube_api_key: str = Field(...)  # Required field for YouTube API key

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3.5:4b"
    embedding_model: str = "nomic-embed-text"

    model_config = SettingsConfigDict(
        env_file=".env",   # Specify the path to your .env file
        env_file_encoding="utf-8",  
        extra="ignore" # Ignore any extra fields in the .env file that are not defined in the Settings class
    )


settings = Settings()




    
