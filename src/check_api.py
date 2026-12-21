"""Quick check that the Anthropic API key works."""
import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()

message = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=100,
    messages=[{"role": "user", "content": "In one sentence, what is a silicon photomultiplier?"}],
)
print(message.content[0].text)