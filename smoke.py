from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=100,
    messages=[
        {"role": "user", "content": "Say 'Setup works, just fine. Yeah!' ...and nothing else."}
        ],
)

print(response.content[0].text)
