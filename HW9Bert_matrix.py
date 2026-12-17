!pip install datasets transformers scikit - learn torch seaborn matplotlib - q

import pandas as pd
import numpy as np
import torch
import re
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import seaborn as sns
import matplotlib.pyplot as plt


def assign_label(text):
    text = text.lower()

    assistant_patterns = [
        r'алис[аеыуой]',
        r'голосов\w* помощник',
        r'голосов\w* ассистент',
        r'voice assistant',
        r'речев\w* интерфейс',
        r'speech recognition',
        r'tts|text-to-speech',
        r'asr|automatic speech',
        r'навык\w* алис',
        r'станци\w*',
    ]

    cloud_patterns = [
        r'облак\w*',
        r'\bcloud\b',
        r'yandex cloud',
        r'облачн\w* платформ',
        r'облачн\w* сервис',
        r'облачн\w* хранилищ',
        r'облачн\w* инфраструктур',
        r'kubernetes|k8s',
        r'docker',
        r'виртуализаци\w*',
        r's3|object storage',
        r'iaas|paas|saas',
    ]

    security_patterns = [
        r'мошеннич\w*',
        r'спам\w*',
        r'антифрод\w*',
        r'фрод\w*',
        r'безопасн\w*',
        r'защит\w*',
        r'уязвим\w*',
        r'антивирус\w*',
        r'шифрован\w*',
        r'кибербезопасн\w*',
        r'информационн\w* безопасн',
        r'аутентификаци\w*',
        r'авторизаци\w*',
        r'проникновен\w*',
        r'атак\w*',
        r'ddos|bruteforce',
        r'пентест\w*|pentest',
        r'сканер\w* уязвим',
        r'взлом\w*',
        r'фишинг\w*',
        r'вредоносн\w*',
    ]

    for pattern in assistant_patterns:
        if re.search(pattern, text):
            return 'assistant'
    for pattern in cloud_patterns:
        if re.search(pattern, text):
            return 'cloud'
    for pattern in security_patterns:
        if re.search(pattern, text):
            return 'security'
    return None


ds = load_dataset("Kirili4ik/yandex_jobs")
df = pd.DataFrame(ds['train'])
df['text'] = df['Description'].astype(str)
df['label'] = df['text'].apply(assign_label)
df_labeled = df.dropna(subset=['label']).copy()

print("До балансировки:")
print(df_labeled['label'].value_counts())

min_count = df_labeled['label'].value_counts().min()
df_balanced = df_labeled.groupby('label').apply(
    lambda x: x.sample(n=min_count, random_state=42)
).reset_index(drop=True)

print(f"\nПосле балансировки (по {min_count}):")
print(df_balanced['label'].value_counts())

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df_balanced['text'].tolist(), df_balanced['label'].tolist(),
    test_size=0.3, random_state=42, stratify=df_balanced['label']
)

model_name = "cointegrated/rubert-tiny2"
tokenizer = AutoTokenizer.from_pretrained(model_name)

label2id = {'assistant': 0, 'cloud': 1, 'security': 2}
id2label = {v: k for k, v in label2id.items()}

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=256)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=256)


class VacancyDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = [label2id[l] for l in labels]

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = VacancyDataset(train_encodings, train_labels)
test_dataset = VacancyDataset(test_encodings, test_labels)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=id2label, label2id=label2id
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
        'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
    }


training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=10,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy='epoch',
    save_strategy='no',
    logging_steps=5,
    learning_rate=2e-5,
    report_to='none'
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

preds_output = trainer.predict(test_dataset)
y_pred = np.argmax(preds_output.predictions, axis=-1)
y_true = preds_output.label_ids

results_df = pd.DataFrame({
    'text': [t[:100] + '...' for t in test_texts],
    'true_label': [id2label[i] for i in y_true],
    'predicted_label': [id2label[i] for i in y_pred],
})
print(results_df.head(10))

print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
print("Precision (macro):", round(precision_score(y_true, y_pred, average='macro', zero_division=0), 3))
print("Recall (macro):", round(recall_score(y_true, y_pred, average='macro', zero_division=0), 3))
print("F1 (macro):", round(f1_score(y_true, y_pred, average='macro', zero_division=0), 3))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['assistant', 'cloud', 'security'],
            yticklabels=['assistant', 'cloud', 'security'])
plt.xlabel('предсказано')
plt.ylabel('истинно')
plt.title('сonfusion мatrix')
plt.show()
