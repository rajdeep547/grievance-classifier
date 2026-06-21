import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    set_seed
)
from datasets import Dataset
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import json
import warnings
warnings.filterwarnings('ignore')
import os

# Set seed for reproducibility
set_seed(42)

# ============================================
# STEP 1: LOAD AND EXPLORE YOUR DATA
# ============================================

print("="*60)
print("📂 LOADING YOUR GRIEVANCE DATASET")
print("="*60)

# Load the Excel file
df = pd.read_excel('final_training_dataset.xlsx')

print(f"\n✅ Loaded {len(df)} rows")
print(f"📊 Columns: {df.columns.tolist()}")
print(f"🏷️ Unique intent labels: {df['Intent Label'].nunique()}")

# Display intent distribution
print("\n📊 Intent Label Distribution:")
intent_counts = df['Intent Label'].value_counts()
for intent, count in intent_counts.head(10).items():
    print(f"  - {intent}: {count} samples")

# ============================================
# STEP 2: CLEAN AND PREPARE DATA
# ============================================

print("\n🧹 Cleaning data...")

# Extract only the columns we need
df = df[['Grievance Text', 'Intent Label']].copy()

# Remove rows with empty text or labels
df = df.dropna(subset=['Grievance Text', 'Intent Label'])
df = df[df['Grievance Text'].str.strip() != '']
df = df[df['Intent Label'].str.strip() != '']

# Remove any rows with very short text (less than 3 characters)
df = df[df['Grievance Text'].str.len() > 3]

print(f"✅ After cleaning: {len(df)} rows")

# ============================================
# STEP 3: ENCODE LABELS
# ============================================

print("\n🏷️ Encoding intent labels...")

# Convert text labels to numbers
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['Intent Label'])

# Display label mapping
label_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
print(f"\n📋 Label mapping (first 10):")
for i, (label, code) in enumerate(list(label_mapping.items())[:10]):
    print(f"  {code}: {label}")

num_labels = len(label_encoder.classes_)
print(f"\n📊 Total intent classes: {num_labels}")

# ============================================
# STEP 4: SPLIT DATA FOR TRAINING
# ============================================

print("\n✂️ Splitting data into train, validation, and test sets...")

# First split: 80% train, 20% temp (validation + test)
train_texts, temp_texts, train_labels, temp_labels = train_test_split(
    df['Grievance Text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# Second split: 50% of temp = validation, 50% = test (so 10% each of total)
val_texts, test_texts, val_labels, test_labels = train_test_split(
    temp_texts,
    temp_labels,
    test_size=0.5,
    random_state=42,
    stratify=temp_labels
)

print(f"\n📚 Training samples: {len(train_texts)}")
print(f"🧪 Validation samples: {len(val_texts)}")
print(f"🔬 Test samples: {len(test_texts)}")

# ============================================
# STEP 5: LOAD PRE-TRAINED MODEL
# ============================================

print("\n🤖 Loading pre-trained model...")

model_name = "AventIQ-AI/Bert-base-uncased-intent-classification"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load model with custom number of labels
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    ignore_mismatched_sizes=True
)

print(f"✅ Model loaded with {num_labels} output classes")

# ============================================
# STEP 6: TOKENIZE THE DATA
# ============================================

print("\n🔤 Tokenizing the dataset...")

def tokenize_function(texts, labels):
    """Tokenize the texts and return a dataset"""
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors=None
    )
    
    dataset = Dataset.from_dict({
        'input_ids': encodings['input_ids'],
        'attention_mask': encodings['attention_mask'],
        'labels': labels
    })
    
    return dataset

# Create datasets
train_dataset = tokenize_function(train_texts, train_labels)
val_dataset = tokenize_function(val_texts, val_labels)
test_dataset = tokenize_function(test_texts, test_labels)

print(f"✅ Training dataset: {len(train_dataset)} samples")
print(f"✅ Validation dataset: {len(val_dataset)} samples")
print(f"✅ Test dataset: {len(test_dataset)} samples")

# ============================================
# STEP 7: SET UP TRAINING ARGUMENTS
# ============================================

print("\n⚙️ Configuring training parameters...")

# Data collator for dynamic padding
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Training arguments
training_args = TrainingArguments(
    output_dir="./grievance_model_results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    warmup_steps=100,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    push_to_hub=False,
    report_to="none",
    fp16=True if torch.cuda.is_available() else False,
    save_total_limit=2,
    dataloader_drop_last=False,
    # Remove deprecated logging_dir
)

print("✅ Training configuration ready")

# ============================================
# STEP 8: DEFINE METRICS FUNCTION
# ============================================

def compute_metrics(eval_pred):
    """Compute accuracy and F1 score for evaluation"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1
    }

# ============================================
# STEP 9: CREATE THE TRAINER (FIXED - removed tokenizer argument)
# ============================================

print("\n🚀 Initializing the trainer...")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ============================================
# STEP 10: TRAIN THE MODEL
# ============================================

print("\n🏋️ Starting training...")
print("="*60)

trainer.train()

print("✅ Training complete!")
print("="*60)

# ============================================
# STEP 11: EVALUATE THE MODEL
# ============================================

print("\n📊 Evaluating the model...")

# Evaluate on validation set
val_results = trainer.evaluate()
print(f"\n📈 Validation Results:")
print(f"  - Accuracy: {val_results['eval_accuracy']:.4f}")
print(f"  - F1 Score: {val_results['eval_f1']:.4f}")
print(f"  - Loss: {val_results['eval_loss']:.4f}")

# ============================================
# STEP 12: SAVE THE TRAINED MODEL
# ============================================

print("\n💾 Saving the trained model...")

# Create directory for the final model
os.makedirs("./grievance_intent_model", exist_ok=True)

# Save model and tokenizer
model.save_pretrained("./grievance_intent_model")
tokenizer.save_pretrained("./grievance_intent_model")

# Save the label encoder mapping
with open("./grievance_intent_model/label_mapping.json", "w") as f:
    json.dump(label_mapping, f)

print("✅ Model saved to './grievance_intent_model'")

# ============================================
# STEP 13: GENERATE CLASSIFICATION REPORT
# ============================================

print("\n📋 Generating detailed classification report...")

# Get predictions on test set
test_predictions = trainer.predict(test_dataset)
test_pred_labels = np.argmax(test_predictions.predictions, axis=1)

# Generate classification report
report = classification_report(
    test_labels, 
    test_pred_labels,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

# Save the report
with open("./grievance_intent_model/classification_report.json", "w") as f:
    json.dump(report, f, indent=2)

# Print summary
print("\n📊 Classification Report Summary:")
print("-" * 60)
print(f"Total Classes: {len(label_encoder.classes_)}")
print(f"Test Accuracy: {report['accuracy']:.4f}")
print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")
print(f"Weighted F1: {report['weighted avg']['f1-score']:.4f}")
print("-" * 60)

# ============================================
# STEP 14: TEST WITH SAMPLE QUERIES
# ============================================

print("\n🧪 Testing the trained model with sample queries...")

def predict_intent(text, model, tokenizer, label_encoder, device="cpu"):
    """Predict the intent of a single text"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        prediction = torch.argmax(logits, dim=-1)
    
    predicted_label = label_encoder.inverse_transform(prediction.cpu().numpy())[0]
    confidence = probabilities[0][prediction[0]].item()
    return predicted_label, confidence

# Move model to CPU for testing
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Test queries from your dataset
test_queries = [
    "Sir main SC category ka student hoon, mujhe pre-matric scholarship ke baare mein puri information chahiye, kahan apply karein",
    "Unable to login after password change on new portal.",
    "Not Download migration certificate from website.",
    "Provisional certificate ke liye apply kiya tha online, par college ne forward nahi kiya university ko.",
    "Sir apna mobile number portal pe update karna hai kyunki OTP wrong number pe jaata hai",
    "Scholarship application ke liye required marksheet university portal pe available nahi hai, manual submission possible hai",
    "Degree nahi mili abhi tak, job ke liye urgent chahiye.",
    "Sir hamari batch ka provisional certificate collectively kab issue hoga? 6 students waiting hain.",
]

print("\n📝 Sample Predictions:")
print("-" * 70)
for query in test_queries:
    intent, confidence = predict_intent(query, model, tokenizer, label_encoder, device)
    print(f"Query: {query[:60]}...")
    print(f"  ➜ Intent: {intent} (Confidence: {confidence:.2%})")
    print("-" * 70)

# ============================================
# STEP 15: SAVE TRAINING HISTORY
# ============================================

print("\n📝 Saving training summary...")

training_summary = {
    "total_samples": len(df),
    "num_classes": num_labels,
    "train_samples": len(train_texts),
    "val_samples": len(val_texts),
    "test_samples": len(test_texts),
    "train_accuracy": val_results['eval_accuracy'],
    "train_f1": val_results['eval_f1'],
    "test_accuracy": report['accuracy'],
    "test_f1_weighted": report['weighted avg']['f1-score'],
    "model_name": model_name,
    "classes": list(label_encoder.classes_),
}

with open("./grievance_intent_model/training_summary.json", "w") as f:
    json.dump(training_summary, f, indent=2)

print("✅ Training summary saved!")

print("\n🎉 Fine-tuning complete! Model is ready for use.")

# ============================================
# STEP 16: GENERATE CONFUSION MATRIX SUMMARY
# ============================================

print("\n📊 Confusion matrix summary...")

# Get confusion matrix
cm = confusion_matrix(test_labels, test_pred_labels)

print("\nTop misclassifications:")
for i in range(min(10, len(label_encoder.classes_))):
    row = cm[i]
    top_pred = np.argsort(-row)[:3]
    true_class = label_encoder.classes_[i]
    if np.sum(row) > 0:
        print(f"\nTrue: {true_class}")
        for j in top_pred:
            if row[j] > 0:
                pred_class = label_encoder.classes_[j]
                print(f"  → Predicted: {pred_class} ({row[j]} times)")

print("\n🎉 All done! Your fine-tuned model is ready!")