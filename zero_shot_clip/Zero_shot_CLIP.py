from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np
from tqdm.auto import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"


imagenette = load_dataset(
    "frgfm/imagenette",
    '320px',
    split='validation',
    revision="4d512db"
    )


labels = imagenette.info.features['label'].names

clip_labels = [f"a photo of a {label}" for label in labels]

model_id = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_id)
model = CLIPModel.from_pretrained(model_id)
model.to(device)
label_tokens = processor(
    text=clip_labels,
    padding=True,
    images=None,
    return_tensors='pt'
).to(device)

label_emb = model.get_text_features(**label_tokens)
#detach from pytorch gradient computation
label_emb = label_emb.detach().cpu().numpy()

#normalization
label_emb = label_emb / np.linalg.norm(label_emb, axis=0)

image = processor(
    text=None,
    images=imagenette[9]['image'],
    return_tensors='pt'
)['pixel_values'].to(device)
img_emb = model.get_image_features(image)

img_emb = img_emb.detach().cpu().numpy()

scores = np.dot(img_emb, label_emb.T)

print("The image is of class =>", labels[np.argmax(scores[0])])

preds = []
batch_size = 32

for i in tqdm(range(0, len(imagenette), batch_size)):
  i_end = min(i + batch_size, len(imagenette))
  images = processor(
      text = None,
      images = imagenette[i:i_end]['image'],
      return_tensors='pt'
  )['pixel_values'].to(device)

  img_emb = model.get_image_features(images)
  img_emb = img_emb.detach().cpu().numpy()
  scores = np.dot(img_emb, label_emb.T)
  preds.extend(np.argmax(scores, axis=1))
  
  
  true_preds = []
for i, label in enumerate(imagenette['label']):
  if label == preds[i]:
    true_preds.append(1)
  else:
    true_preds.append(0)

print("Overall prediction accuracy => ", sum(true_preds)/len(true_preds))

