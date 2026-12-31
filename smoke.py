from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=100,
    messages=[
        {"role": "user", "content": "Say 'Setup works, just fine. Yeah!' ...and nothing else."}
        ],
)

print(response.content[0].text)
