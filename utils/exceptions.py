class UnsupportedLanguage(Exception):
    def __init__(self, language):
        super().__init__(f"Unsupported language: {language}")
