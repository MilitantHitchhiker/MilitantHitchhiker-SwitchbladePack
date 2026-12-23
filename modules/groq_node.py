import json
import os
import re
import stat

try:
    from groq import Groq, APITimeoutError, APIConnectionError
except ImportError as e:  # the pack's loader logs this and skips the node; nothing is installed from here
    raise ImportError("Groq API Prompt Enhancer needs the groq package: pip install -r requirements.txt") from e

# Groq's current chat models, each with the request option that keeps its reasoning out of the answer.
# The three this node listed before (gemma2-9b-it, llama-3.1-8b-instant, llama-3.3-70b-versatile) are on
# Groq's deprecations page as shut down.
MODELS = {
    "openai/gpt-oss-20b": {"reasoning_effort": "low"},
    "openai/gpt-oss-120b": {"reasoning_effort": "low"},
    "qwen/qwen3.8-27b": {"reasoning_effort": "none"},
}

class GroqAPIPromptEnhancer:
    def __init__(self):
        self.config_path = os.path.join(os.path.dirname(__file__), "groq_config.json")
        self.load_config()

    def load_config(self):
        try:
            with open(self.config_path, "r") as f:
                self.config = json.load(f)
        except FileNotFoundError:
            # Create a config with default values
            self.config = {"api_key": "", "system_prompt": ""}
            self.save_config()
            print(f"groq_config.json created with default values. Please edit at: {self.config_path}")
        except json.JSONDecodeError:
            print(f"Error decoding groq_config.json. Please ensure it is valid JSON at: {self.config_path}")
            # Reset to default values
            self.config = {"api_key": "", "system_prompt": ""}
            self.save_config()

    def save_config(self):
        with open(self.config_path, "w") as f:
            json.dump(self.config, f, indent=4)
        os.chmod(self.config_path, stat.S_IRUSR | stat.S_IWUSR)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": (list(MODELS),),
                "text": ("STRING", {"multiline": True}),
            },
            "optional": {
                "override_system_prompt": ("STRING", {"multiline": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_text",)
    FUNCTION = "execute"
    CATEGORY = "MilitantAI/Switchblade/Text Processing"

    def execute(self, model, text, override_system_prompt=None):
        if not self.config.get("api_key"):
            return ("Error: API key not configured. Please edit groq_config.json",)

        # Correctly handle the default system prompt
        system_prompt_to_use = override_system_prompt if override_system_prompt else self.config.get("system_prompt", "")

        client = Groq(api_key=self.config["api_key"])

        messages = []
        if system_prompt_to_use:
            messages.append({"role": "system", "content": system_prompt_to_use})
        messages.append({"role": "user", "content": text})

        def ask(options):
            # these models reason before they answer and the reasoning shares the token budget, so it is 2048, not 1024;
            # extra_body carries the newer request fields whatever the installed groq package's version
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.5,
                top_p=1,
                stop=None,
                stream=False,
                extra_body={"max_completion_tokens": 2048, **options}
            )

        try:
            options = MODELS.get(model, {})
            try:
                completion = ask(options)
            except Exception as e:
                # an option the model no longer takes comes back as a 400: ask once more without it
                if not options or getattr(e, "status_code", None) != 400:
                    raise
                completion = ask({})
            text = completion.choices[0].message.content or ""
            if "<think>" in text:  # reasoning left in the answer is not part of the prompt
                text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL).strip()
            if not text.strip():
                return ("Groq API Error: the model returned no text",)
            return (text,)

        except APITimeoutError as e:
            return (f"Groq API Timeout Error: {e}",)
        except APIConnectionError as e:
            return (f"Groq API Connection Error: {e}",)
        except Exception as e:
            return (f"Groq API Error: {e}",)

NODE_CLASS_MAPPINGS = {
    "GroqAPIPromptEnhancer": GroqAPIPromptEnhancer
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GroqAPIPromptEnhancer": "Groq API Prompt Enhancer"
}