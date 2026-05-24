import sys
from transformers import pipeline

print("📥 Loading local Hugging Face instruction-tuned LLM engine...")

# Updated task and model for seamless local Mac execution
try:
    generator = pipeline("text-generation", model="gpt2")
    print("🤖 LLM Engine Loaded Successfully!\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

def generate_admin_response(grievance):
    # Construct a highly structured prompt context
    prompt = f"Grievance: {grievance}\nOfficial Administrative Response:"
    
    print("🧠 Thinking... Processing prompt through the model framework...")
    # max_new_tokens ensures it appends a clean response
    outputs = generator(prompt, max_new_tokens=40, num_return_sequences=1, pad_token_id=50256)
    return outputs[0]['generated_text']

if __name__ == "__main__":
    sample_issue = "The website is completely down. I am unable to upload my certificate."
    response = generate_admin_response(sample_issue)
    print("\n--- 📢 Final System Output ---")
    print(response)