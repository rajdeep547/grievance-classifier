import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os

# ============================================
# LOAD THE MODEL
# ============================================

print("="*60)
print("🤖 LOADING YOUR GRIEVANCE MODEL")
print("="*60)

model_path = "./grievance_intent_model"

# Check if model exists
if not os.path.exists(model_path):
    print(f"❌ ERROR: Model not found at {model_path}")
    print("Make sure you've extracted the model folder.")
    exit()

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# Load label mapping
with open(f"{model_path}/label_mapping.json", "r") as f:
    label_mapping = json.load(f)

# Load training summary
try:
    with open(f"{model_path}/training_summary.json", "r") as f:
        summary = json.load(f)
    print(f"✅ Model loaded successfully!")
    print(f"📊 Trained on {summary['total_samples']} samples")
    print(f"📈 Validation Accuracy: {summary['train_accuracy']:.4f}")
    print(f"📊 Number of classes: {summary['num_classes']}")
except:
    print(f"✅ Model loaded with {len(label_mapping)} intents!")

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"💻 Using: {device}")

# ============================================
# PREDICTION FUNCTIONS
# ============================================

def predict_intent(text):
    """Predict intent for a single text"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        prediction = torch.argmax(logits, dim=-1)
    
    label_id = str(prediction.cpu().numpy()[0])
    confidence = probabilities[0][prediction[0]].item()
    intent = label_mapping[label_id]
    
    return intent, confidence

def predict_batch(texts):
    """Predict intents for multiple texts"""
    results = []
    for text in texts:
        intent, confidence = predict_intent(text)
        results.append({
            'text': text,
            'intent': intent,
            'confidence': confidence
        })
    return results

# ============================================
# TEST THE MODEL
# ============================================

print("\n" + "="*60)
print("🧪 TESTING THE MODEL")
print("="*60)

test_queries = [
    "Sir main SC category ka student hoon, mujhe pre-matric scholarship ke baare mein puri information chahiye",
    "Unable to login after password change on new portal",
    "Not Download migration certificate from website",
    "Provisional certificate ke liye apply kiya tha online",
    "Degree nahi mili abhi tak, job ke liye urgent chahiye",
    "Marksheet mein father's name galat hai",
    "Hostel mein pani supply irregular hai",
    "Fee jama ki thi lekin portal pe status pending hai",
]

print("\n📝 Predictions:\n")
for query in test_queries:
    intent, confidence = predict_intent(query)
    print(f"Query: {query[:50]}...")
    print(f"  ➜ Intent: {intent} (Confidence: {confidence:.2%})")
    print()

# ============================================
# INTERACTIVE MODE
# ============================================

print("="*60)
print("💬 INTERACTIVE MODE")
print("="*60)
print("Type your grievance and press Enter.")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("📝 You: ")
    if user_input.lower() in ['quit', 'exit', 'bye']:
        print("👋 Goodbye!")
        break
    if user_input.strip():
        intent, confidence = predict_intent(user_input)
        print(f"🎯 Intent: {intent} (Confidence: {confidence:.2%})")