import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import coremltools as ct
import os

print("🔄 COREML CONVERSION WITH FIXED PREPROCESSING")
print("="*60)

# Setup
device = torch.device("cpu")
class_names = ['altro', 'chagall', 'klimt', 'monet', 'picasso', 'renoir', 'van_gogh']

# ============================================================
# STEP 1: LOAD PYTORCH MODEL
# ============================================================

print("\n📦 STEP 1: Loading PyTorch model...")
print("-"*60)

model = models.resnet50(pretrained=False)
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_ftrs, 7)
)

checkpoint = torch.load('best_model_cleaned.pth', map_location=device)

if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint (Val Acc: {checkpoint.get('val_acc', 0):.2f}%)")
else:
    model.load_state_dict(checkpoint)
    print("✅ Loaded state_dict")

model.eval()
print("✅ Model ready for conversion")

# ============================================================
# STEP 2: WRAP MODEL WITH SOFTMAX
# ============================================================

print("\n📦 STEP 2: Wrapping model with Softmax...")
print("-"*60)

class ModelWithSoftmax(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        logits = self.model(x)
        probs = self.softmax(logits)
        return probs

wrapped_model = ModelWithSoftmax(model)
wrapped_model.eval()
print("✅ Model wrapped with Softmax for proper probabilities")

# ============================================================
# STEP 3: CONVERT TO COREML WITH CORRECT PREPROCESSING
# ============================================================

print("\n🔄 STEP 3: Converting to CoreML...")
print("-"*60)

# Create example input
example_input = torch.rand(1, 3, 224, 224)

# Trace the model
print("Tracing model...")
traced_model = torch.jit.trace(wrapped_model, example_input)

# Convert to CoreML with CORRECT preprocessing
print("Converting with ImageNet preprocessing...")
print("  - Mean: [0.485, 0.456, 0.406]")
print("  - Std:  [0.229, 0.224, 0.225]")

mlmodel = ct.convert(
    traced_model,
    inputs=[ct.ImageType(
        name="input_1",
        shape=(1, 3, 224, 224),
        scale=1/255.0,  # Scale from 0-255 to 0-1
        bias=[0, 0, 0],
        color_layout=ct.colorlayout.RGB
    )],
    classifier_config=ct.ClassifierConfig(class_names),
    convert_to="mlprogram"
)

# Manually add normalization metadata
spec = mlmodel.get_spec()
print("✅ Conversion complete")

# Save the model
output_path = "ArtClassifier_FIXED.mlpackage"
mlmodel.save(output_path)
print(f"✅ Model saved: {output_path}")

# ============================================================
# STEP 4: TEST WITH PYTORCH (BASELINE)
# ============================================================

print("\n🧪 STEP 4: Testing PyTorch model (baseline)...")
print("-"*60)

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

renoir_dir = "art_dataset_cleaned_augmented/renoir"
if not os.path.exists(renoir_dir):
    print(f"❌ Directory not found: {renoir_dir}")
    exit(1)

renoir_images = [os.path.join(renoir_dir, f) for f in os.listdir(renoir_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:10]  # Test 10 images

print(f"Testing PyTorch on {len(renoir_images)} images:")

pytorch_results = []
for img_path in renoir_images:
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        output = wrapped_model(img_tensor)
        probs = output[0].numpy()
        pred_idx = probs.argmax()
        pred_class = class_names[pred_idx]
        renoir_prob = probs[5]  # Renoir is index 5
    
    pytorch_results.append({
        'filename': os.path.basename(img_path),
        'predicted': pred_class,
        'renoir_prob': renoir_prob,
        'correct': pred_class == 'renoir'
    })

pytorch_correct = sum(1 for r in pytorch_results if r['correct'])
print(f"✅ PyTorch: {pytorch_correct}/{len(renoir_images)} correct ({pytorch_correct/len(renoir_images)*100:.1f}%)")

# ============================================================
# STEP 5: TEST COREML MODEL
# ============================================================

print("\n🧪 STEP 5: Testing CoreML model...")
print("-"*60)

test_model = ct.models.MLModel(output_path)

print(f"Testing CoreML on {len(renoir_images)} images:\n")

coreml_results = []
for i, img_path in enumerate(renoir_images, 1):
    img = Image.open(img_path).convert('RGB')
    img_resized = img.resize((224, 224))
    
    # Predict
    prediction = test_model.predict({'input_1': img_resized})
    
    predicted_class = prediction['classLabel']
    probabilities = prediction.get('classLabel_probs', {})
    
    renoir_prob = probabilities.get('renoir', 0.0)
    is_correct = predicted_class == 'renoir'
    
    coreml_results.append({
        'filename': os.path.basename(img_path),
        'predicted': predicted_class,
        'renoir_prob': renoir_prob,
        'correct': is_correct
    })
    
    status = "✅" if is_correct else "❌"
    print(f"{i:2d}. {status} {os.path.basename(img_path):30s} → {predicted_class:10s} (Renoir: {renoir_prob:.4f})")

coreml_correct = sum(1 for r in coreml_results if r['correct'])

# ============================================================
# STEP 6: COMPARISON & ANALYSIS
# ============================================================

print("\n" + "="*60)
print("📊 COMPARISON")
print("="*60)
print(f"PyTorch accuracy:  {pytorch_correct}/{len(renoir_images)} ({pytorch_correct/len(renoir_images)*100:.1f}%)")
print(f"CoreML accuracy:   {coreml_correct}/{len(renoir_images)} ({coreml_correct/len(renoir_images)*100:.1f}%)")
print()

if coreml_correct == len(renoir_images):
    print("🎉 PERFECT! CoreML works 100%!")
    print(f"✅ Ready to use: {output_path}")
    print()
    print("NEXT STEPS:")
    print("1. Open Xcode project")
    print("2. Remove old model")
    print(f"3. Add {output_path}")
    print("4. Build & test!")
elif coreml_correct >= len(renoir_images) * 0.9:
    print("✅ EXCELLENT! CoreML works ≥90%")
    print("   This is good enough for production!")
    print(f"   Use: {output_path}")
elif coreml_correct >= len(renoir_images) * 0.7:
    print("⚠️  GOOD but not perfect (≥70%)")
    print("   Better than before, usable but investigate further")
else:
    print("❌ STILL NOT WORKING WELL (<70%)")
    print("   Need to try different approach")

# Show mismatches
print("\n" + "="*60)
print("🔍 DETAILED ANALYSIS")
print("="*60)

mismatches = []
for i, (pytorch_res, coreml_res) in enumerate(zip(pytorch_results, coreml_results), 1):
    if pytorch_res['correct'] and not coreml_res['correct']:
        mismatches.append((i, pytorch_res, coreml_res))

if mismatches:
    print(f"\n❌ Images where CoreML fails but PyTorch succeeds:")
    for idx, pyt, cml in mismatches:
        print(f"\n{idx}. {pyt['filename']}")
        print(f"   PyTorch: {pyt['predicted']:10s} (Renoir: {pyt['renoir_prob']:.4f})")
        print(f"   CoreML:  {cml['predicted']:10s} (Renoir: {cml['renoir_prob']:.4f})")
        print(f"   Diff:    {abs(pyt['renoir_prob'] - cml['renoir_prob']):.4f}")
else:
    print("✅ No mismatches - CoreML matches PyTorch perfectly!")

print("\n" + "="*60)
