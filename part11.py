import os
import json
import argparse
import copy
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import BertTokenizer, BertModel

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import BertTokenizer


class CLEVRDataset(Dataset):
    def __init__(self, questions_path, images_dir, tokenizer_name='bert-base-uncased',
                 max_len=None, mode='train', answer2idx=None):
        
        self.mode = mode
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        
        with open(questions_path, 'r') as f:
            data = json.load(f)
        self.data = data['questions']
        
        self.images_dir = images_dir
        self._process_questions()
        self._process_image_filenames()
        
        if isinstance(mode, str):
            self._process_answers(answer2idx)
        
        self.transform = self._create_transform()
        
        self.max_len = self._calculate_max_len(max_len)

    def _process_questions(self):
        self.questions = []
        for q in self.data:
            self.questions.append(q['question'])
    
    def _process_image_filenames(self):
        self.image_filenames = []
        iterator = iter(self.data)
        while True:
            try:
                item = next(iterator)
                self.image_filenames.append(item['image_filename'])
            except StopIteration:
                break
    
    def _process_answers(self, answer2idx):
        if self.mode == 'test':
            self.answers = None
            self.answer2idx = answer2idx
            return
        
        self.answers = []
        for q in self.data:
            self.answers.append(q['answer'])
        
        self.answer2idx = self._get_answer_mapping(answer2idx)
    
    def _get_answer_mapping(self, answer2idx):
        if answer2idx is not None:
            return answer2idx
        
        unique_answers = set()
        for ans in self.answers:
            unique_answers.add(ans)
        unique_answers = sorted(unique_answers)
        
        mapping = {}
        for idx, ans in enumerate(unique_answers):
            mapping[ans] = idx
        return mapping
    
    def _calculate_max_len(self, max_len):
        if max_len is not None:
            return max_len
        
        max_token_len = 0
        for question in self.questions:
            current_len = len(self.tokenizer.tokenize(question))
            if current_len > max_token_len:
                max_token_len = current_len
        return max_token_len + 1  
    
    def _create_transform(self):
        transform_ops = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]

        should_apply = True if self.mode == 'train' else False
        return transforms.Compose(transform_ops)
    
    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        # Text
        question_text = self.questions[idx]
        base_tokens = ['[CLS]']
        question_tokens = self.tokenizer.tokenize(question_text)
        token_sequence = base_tokens.copy()

        for qt in question_tokens:
            token_sequence.append(qt)

        token_id_list = []
        for token in token_sequence:
            token_id_list.append(self.tokenizer.convert_tokens_to_ids(token))

        current_length = len(token_id_list)
        padding_required = self.max_len - current_length

        if padding_required > 0:
            attention_mask = [1] * current_length + [0] * padding_required
            for _ in range(padding_required):
                token_id_list.append(self.tokenizer.pad_token_id)
        else:
            token_id_list = token_id_list[:self.max_len]
            attention_mask = [1 for _ in range(self.max_len)]

        input_ids = torch.tensor(token_id_list)
        attention_mask = torch.tensor(attention_mask)


        image_path = os.path.join(self.images_dir, self.image_filenames[idx])
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)

        sample = {'input_ids': input_ids,
                  'attention_mask': attention_mask,
                  'image': image}
        if self.mode != 'test':
            label = self.answer2idx[self.answers[idx]]
            sample['label'] = torch.tensor(label, dtype=torch.long)
        return sample

def get_gradient():
    return False

class MultiModalVQA(nn.Module):
    def __init__(self, vocab_size, num_answers, max_len,
                 d_embed=768, num_transformer_layers=6, nhead=8):
        super(MultiModalVQA, self).__init__()

        resnet = models.resnet101(pretrained=True)
        self.resnet = nn.Sequential(*list(resnet.children())[:-2])
        for p in self.resnet.parameters(): p.requires_grad = get_gradient()
        self.img_proj = nn.Linear(2048, d_embed)
      
        self.word_emb = nn.Embedding(vocab_size, d_embed)
        bert = BertModel.from_pretrained("bert-base-uncased")
        with torch.no_grad():
            self.word_emb.weight.data.copy_(
                bert.embeddings.word_embeddings.weight
            )
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_embed))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_embed, nhead=nhead)
        self.text_enc = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
       
        self.cross_attn = nn.MultiheadAttention(d_embed, nhead, batch_first=True)
    
        self.classifier = nn.Sequential(
            nn.Linear(d_embed, 500),
            nn.ReLU(),
            nn.Linear(500, num_answers)
        )

    def forward(self, input_ids, attention_mask, image):
       
        word_embeddings = self.word_emb(input_ids)
        positional_slice = self.pos_emb[:, :input_ids.shape[1]]
        text_features = word_embeddings + positional_slice
        
        text_transposed = text_features.transpose(0, 1)
        encoded_text = self.text_enc(text_transposed)
        encoded_text = encoded_text.transpose(0, 1)
        
        cls_token = encoded_text[:, 0:1]  
        
        visual_features = self.resnet(image)
        batch_size = image.size(0)
        spatial_features = visual_features.view(batch_size, 2048, -1)
        rearranged_features = spatial_features.permute(0, 2, 1)
        projected_visual = self.img_proj(rearranged_features)
        
        attention_output, _ = self.cross_attn(
            query=cls_token,
            key=projected_visual,
            value=projected_visual
        )
        
        compressed_output = attention_output.squeeze(1)
        return self.classifier(compressed_output)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
       
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = self.ce(logits, targets)
    
        p_t = torch.exp(-cross_entropy)
        
        modulator = (1 - p_t).pow(self.gamma)
        focal_term = self.alpha * modulator
        loss = focal_term * cross_entropy
        
        reduction_strategies = {
            'mean': lambda x: x.mean(),
            'sum': lambda x: x.sum(),
        }
        return reduction_strategies.get(self.reduction, lambda x: x)(loss)

def plot_curves(hist, save_dir):
 
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(hist['train_loss']))+1
    
    def _plot_single(type_name, ylabel):
        plt.figure()
        plt.plot(epochs, hist[f'train_{type_name}'], label=f'Train {ylabel}')
        plt.plot(epochs, hist[f'val_{type_name}'], label=f'Val {ylabel}')
        plt.xlabel('Epoch')
        plt.ylabel(ylabel)
        plt.legend()
        return plt
    
    def _save_plot(plt_obj, filename):
        plt_obj.savefig(os.path.join(save_dir, filename))
        plt_obj.close()
    
    loss_plot = _plot_single('loss', 'Loss')
    _save_plot(loss_plot, 'loss_curve.png')
    
    acc_plot = _plot_single('acc', 'Accuracy')
    _save_plot(acc_plot, 'acc_curve.png')


def evaluate_metrics(model, dataloader, device, answer2idx, save_dir=None):
    
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            images = batch['image'].to(device)
            labels = batch['label'].cpu().numpy()
            logits = model(input_ids, attention_mask, images)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds); all_labels.extend(labels)
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    if save_dir:
        with open(os.path.join(save_dir, 'test_metrics.txt'), 'w') as f:
            f.write(f"Accuracy: {acc:.4f}\n")
            f.write(f"Precision: {prec:.4f}\n")
            f.write(f"Recall: {rec:.4f}\n")
            f.write(f"F1-score: {f1:.4f}\n")
    return acc, prec, rec, f1

def visualize_predictions(model, dataset, device, idxs, save_path, answer2idx):
    if not save_path:
        return
    
    inv_map = {v:k for k,v in answer2idx.items()}
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    def _prepare_sample(idx):
        sample = dataset[idx]
        img = sample['image'].permute(1,2,0).numpy()
        q = dataset.questions[idx]
        label = sample['label'].item()
        
        with torch.no_grad():
            inputs = {
                'input_ids': sample['input_ids'].unsqueeze(0).to(device),
                'attention_mask': sample['attention_mask'].unsqueeze(0).to(device),
                'image': sample['image'].unsqueeze(0).to(device)
            }
            logits = model(**inputs)
            pred = logits.argmax(dim=1).item()
            
        return img, q, label, pred
    
    def _plot_subfigure(i, img, q, label, pred):
        plt.subplot(len(idxs), 1, i+1)
        plt.imshow(img)
        plt.axis('off')
        title_text = f"Q: {q}\nGT: {inv_map[label]} | Pred: {inv_map[pred]}"
        plt.title(title_text)

    plt.figure(figsize=(10, 2 * len(idxs)))
    for i, idx in enumerate(idxs):
        img_data, question, true_label, prediction = _prepare_sample(idx)
        _plot_subfigure(i, img_data, question, true_label, prediction)
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def visualize_errors(model, dataset, device, save_path, answer2idx, max_errors=5):
    if not save_path:
        return
    
    inv_map = {v:k for k,v in answer2idx.items()}
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    def _collect_errors():
        error_list = []
        model.eval()
        with torch.no_grad():
            for idx in range(len(dataset)):
                sample = dataset[idx]
                gt = sample['label'].item()
                inputs = (
                    sample['input_ids'].unsqueeze(0).to(device),
                    sample['attention_mask'].unsqueeze(0).to(device),
                    sample['image'].unsqueeze(0).to(device)
                )
                pred = model(*inputs).argmax(dim=1).item()
                if pred != gt:
                    error_list.append((idx, gt, pred))
                if len(error_list) >= max_errors:
                    break
        return error_list
    
    def _plot_error(i, idx, gt, pred):
        sample = dataset[idx]
        img = sample['image'].permute(1,2,0).numpy()
        q = dataset.questions[idx]
        plt.subplot(len(errors), 1, i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Q: {q}\nGT: {inv_map[gt]} | Pred: {inv_map[pred]}")

    errors = _collect_errors()
    plt.figure(figsize=(10, 2 * len(errors)))
    
    for i, (idx, gt, pred) in enumerate(errors):
        _plot_error(i, idx, gt, pred)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    
    running_loss = 0.0
    correct = int(0)
    total = int(0)
    
    def _process_batch(batch):
        input_data = {
            'input_ids': batch['input_ids'].to(device),
            'mask': batch['attention_mask'].to(device),
            'images': batch['image'].to(device),
            'labels': batch['label'].to(device)
        }
        return input_data
    
    def _compute_metrics(outputs, labels, batch_size):
        loss_value = criterion(outputs, labels).item()
        preds = torch.argmax(outputs, dim=1)
        correct_count = torch.sum(preds == labels).item()
        return loss_value * batch_size, correct_count
    
    for batch in dataloader:
        data = _process_batch(batch)
        batch_size = data['input_ids'].shape[0]
        
        if optimizer is not None:
            optimizer.zero_grad()
        
        outputs = model(
            input_ids=data['input_ids'],
            attention_mask=data['mask'],
            image=data['images']
        )
        
        loss = criterion(outputs, data['labels'])
        
        loss.backward()
        if optimizer is not None:
            optimizer.step()
        
        batch_loss, batch_correct = _compute_metrics(
            outputs, data['labels'], batch_size
        )
        running_loss += batch_loss
        correct += batch_correct
        total += batch_size
    
    return (running_loss / total), (correct / total)

def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    
    total_loss = 0.0
    correct_predictions = 0
    sample_count = 0
    
    def _process_batch(batch):
        return {
            'input_tokens': batch['input_ids'].to(device),
            'attention': batch['attention_mask'].to(device),
            'visual': batch['image'].to(device),
            'targets': batch['label'].to(device)
        }
    
    def _compute_batch_metrics(outputs, targets):
        batch_loss = criterion(outputs, targets)
        predicted = torch.argmax(outputs, dim=1)
        correct = torch.sum(predicted == targets).item()
        return batch_loss, correct
    
    with torch.no_grad():
        for batch in dataloader:
            processed = _process_batch(batch)
            current_batch_size = processed['input_tokens'].shape[0]
            
            model_output = model(
                attention_mask=processed['attention'],
                input_ids=processed['input_tokens'],
                image=processed['visual']
            )
            
            loss_value, batch_correct = _compute_batch_metrics(
                model_output, processed['targets']
            )
            
            total_loss += loss_value.item() * current_batch_size
            correct_predictions += batch_correct
            sample_count += current_batch_size
    
    average_loss = total_loss / sample_count
    accuracy = correct_predictions / sample_count
    return average_loss, accuracy

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    
    if args.mode == 'train':
        q_train = os.path.join(args.dataset, 'questions', 'CLEVR_trainA_questions.json')
        q_val   = os.path.join(args.dataset, 'questions', 'CLEVR_valA_questions.json')
        img_train = os.path.join(args.dataset, 'images', 'trainA')
        img_val   = os.path.join(args.dataset, 'images', 'valA')
    else:
        q_test = os.path.join(args.dataset, 'questions', 'CLEVR_testB_questions.json')
        img_test = os.path.join(args.dataset, 'images', 'testB')

   
    if args.mode == 'train':
        train_ds = CLEVRDataset(q_train, img_train, mode='train')
        answer2idx = train_ds.answer2idx
        val_ds = CLEVRDataset(q_val, img_val, mode='val',
                              answer2idx=answer2idx, max_len=train_ds.max_len)
    else:
       
        ckpt = torch.load(args.model_path, map_location=device)    
        answer2idx = ckpt['answer2idx']
        max_len     = ckpt['max_len']
        test_ds = CLEVRDataset(q_test, img_test, mode='val',
                               answer2idx=answer2idx, max_len=max_len)

    
    if args.mode == 'train':
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4)
        vocab_size   = train_ds.tokenizer.vocab_size
        num_answers  = len(answer2idx)
        max_len      = train_ds.max_len
    else:
        test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        vocab_size   = test_ds.tokenizer.vocab_size
        num_answers  = len(answer2idx)

    
    model = MultiModalVQA(vocab_size, num_answers, max_len).to(device)

    if args.mode == 'train':
        ckpt = torch.load(args.model_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        bert = BertModel.from_pretrained("bert-base-uncased")
        with torch.no_grad():
            model.word_emb.weight.copy_(bert.embeddings.word_embeddings.weight)
        model.word_emb.weight.requires_grad = True
        for p in model.resnet.parameters():
            p.requires_grad = True
        print("ResNet101 unfrozen; now fine tuning image encoder.")
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.learning_rate
        )
        
        # optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        # criterion = nn.CrossEntropyLoss()
        criterion = FocalLoss(alpha=1.0, gamma=2.0, reduction='mean')
        history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
        best_val_loss, best_val_acc = np.inf, 0.0
        best_wts = copy.deepcopy(model.state_dict())
        
        for epoch in range(1, args.num_epochs+1):
            tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            vl_loss, vl_acc = eval_epoch(model, val_loader,   criterion, device)
            history['train_loss'].append(tr_loss)
            history['val_loss'].append(vl_loss)
            history['train_acc'].append(tr_acc)
            history['val_acc'].append(vl_acc)
            print(f"Epoch {epoch}: train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f},"
                  f" val_loss={vl_loss:.4f}, val_acc={vl_acc:.4f}")
            if vl_loss < best_val_loss or vl_acc > best_val_acc:
                best_val_loss, best_val_acc = min(vl_loss, best_val_loss), max(vl_acc, best_val_acc)
                best_wts = copy.deepcopy(model.state_dict())
                checkpoint = {
                    'model_state_dict': best_wts,
                    'answer2idx':       answer2idx,
                    'max_len':          max_len
                }
                torch.save(checkpoint, os.path.join(args.save_path,f'best_model_{epoch}.pth'))
        
        checkpoint = {
            'model_state_dict': best_wts,
            'answer2idx':       answer2idx,
            'max_len':          max_len
        }
        torch.save(checkpoint, os.path.join(args.save_path,'best_model_final.pth'))
        plot_curves(history, args.save_path)

    else:
        
        model.load_state_dict(ckpt['model_state_dict'])
        acc, prec, rec, f1 = evaluate_metrics(model, test_loader, device,
                                              answer2idx, save_dir=args.save_path)
        print(f"Test — Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")
        
        if args.save_path is not None:
            visualize_predictions(model, test_ds, device,
                                idxs=list(range(5)),
                                save_path=os.path.join(args.save_path, 'predictions.png'),
                                answer2idx=answer2idx)
            
            visualize_errors(model, test_ds, device,
                            save_path=os.path.join(args.save_path, 'errors.png'),
                            answer2idx=answer2idx)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train','inference'], required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--save_path', default=None)
    parser.add_argument('--model_path', help='Path to best_model_final.pth for inference')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--num_epochs', type=int, default=12)
    args = parser.parse_args()
    main(args)
