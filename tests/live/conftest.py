def pytest_addoption(parser):
    parser.addoption("--live", action="store_true")
    parser.addoption("--external", action="store_true")
    parser.addoption(
        "--provider", choices=["ollama", "compatible", "gemini", "openai", "anthropic"]
    )
