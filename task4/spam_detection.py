"""
spam_detection.py
-----------------
Spam Email Detection using Scikit-learn.
Trains and evaluates multiple classifiers using TF-IDF features.

Install dependencies:
    pip install scikit-learn pandas numpy matplotlib seaborn

Usage:
    python spam_detection.py
"""

import re
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

plt.rcParams.update({'figure.dpi': 110, 'font.size': 10})
sns.set_theme(style='whitegrid')

# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────

spam_emails = [
    "Congratulations! You've won a $1,000 gift card. Click here to claim now!",
    "FREE entry in 2 a weekly competition to win FA Cup final tickets!",
    "URGENT: Your account has been compromised. Verify immediately at this link.",
    "You have been selected for a special offer. Reply YES to claim your prize.",
    "Make money fast! Work from home and earn $5000 per week guaranteed.",
    "Buy cheap medications online. No prescription needed. Huge discounts!",
    "Your loan has been approved! Click here to get $10,000 instantly.",
    "Hot singles in your area are waiting to meet you. Click now!",
    "Limited time offer! Get 90% off on all products. Shop now before it expires!",
    "You are the lucky winner of our monthly draw. Claim your prize today!",
    "Lose 30 pounds in 30 days with this miracle pill. Doctor recommended!",
    "Your PayPal account is suspended. Verify your identity immediately.",
    "Earn money by filling out surveys. $500 per survey, no experience needed!",
    "FREE iPhone 15 Pro for the first 100 responders. Act now!",
    "Investment opportunity of a lifetime! 300% returns guaranteed. Join today.",
    "Your package could not be delivered. Click here to reschedule delivery.",
    "Win a luxury vacation for two! You've been specially selected.",
    "Cheap Viagra and Cialis. Buy online without prescription. Best prices!",
    "You owe back taxes. Call immediately to avoid legal action.",
    "Exclusive deal just for you! Click this link to unlock your reward.",
    "Nigerian prince needs your help to transfer $50 million. Share profits!",
    "Your credit score can be improved overnight. Apply for free today!",
    "Get rich quick! Our secret trading system guarantees daily profits.",
    "You've been chosen for a trial of our new weight loss formula.",
    "Final warning: Your subscription will be cancelled unless you click here.",
    "Claim your complimentary gift! No purchase necessary. Limited time.",
    "Lowest mortgage rates! Refinance now and save thousands every month.",
    "Virus detected on your computer! Download our free antivirus immediately.",
    "Congratulations, you qualified for a $0 interest credit card!",
    "Special promo code inside! Click to reveal your exclusive discount.",
]

ham_emails = [
    "Hi John, can we reschedule our meeting to 3pm tomorrow? Thanks.",
    "Please find attached the quarterly report for your review.",
    "The project deadline has been moved to next Friday. Please plan accordingly.",
    "Hi, just checking in to see how the presentation is going.",
    "Can you send me the latest version of the budget spreadsheet?",
    "Reminder: Team standup at 10am. Please bring your weekly updates.",
    "I reviewed your proposal and have a few suggestions. Let's discuss.",
    "Your flight booking is confirmed. Check-in opens 24 hours before departure.",
    "Thanks for attending the workshop yesterday. Hope you found it useful!",
    "Please complete the annual performance review by end of this week.",
    "The client has approved the design mockups. We can proceed to development.",
    "Your library book is due for return on Thursday. Please renew or return it.",
    "Lunch at the usual place? Let me know if 12:30 works for you.",
    "I've pushed the latest code changes to the main branch. Please review.",
    "The invoice for last month's services is attached. Payment due in 30 days.",
    "Happy birthday! Hope you have a wonderful day with family and friends.",
    "The new office policy document has been uploaded to the shared drive.",
    "Your appointment with Dr. Smith is confirmed for Monday at 2pm.",
    "Please RSVP to the company picnic by Friday so we can finalize catering.",
    "I found a great article on machine learning you might find interesting.",
    "The server maintenance is scheduled for Sunday night from 2am to 4am.",
    "Could you review the pull request I submitted this morning?",
    "Thanks for your help with the onboarding process last week.",
    "The weekly newsletter is now available. Check the company portal.",
    "Your password was changed successfully. Contact IT if this wasn't you.",
    "The conference call is at 4pm. Please use the link in the calendar invite.",
    "Congratulations on completing the certification course! Well done.",
    "Here are the meeting notes from yesterday. Let me know if I missed anything.",
    "The new software update is available. Please install it at your convenience.",
    "I'll be out of the office next Monday. Please contact Sarah for urgent matters.",
]


def augment(samples, n):
    random.seed(42)
    result = list(samples)
    while len(result) < n:
        s = random.choice(samples)
        words = s.split()
        random.shuffle(words)
        result.append(' '.join(words))
    return result[:n]


def build_dataset():
    spam_aug = augment(spam_emails, 200)
    ham_aug  = augment(ham_emails,  300)
    df = pd.DataFrame({
        'label': ['spam'] * len(spam_aug) + ['ham'] * len(ham_aug),
        'text':  spam_aug + ham_aug
    }).sample(frac=1, random_state=42).reset_index(drop=True)
    df['label_num']   = (df['label'] == 'spam').astype(int)
    df['text_length'] = df['text'].apply(len)
    df['word_count']  = df['text'].apply(lambda x: len(x.split()))
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\$[\d,]+', ' money ', text)
    text = re.sub(r'\d+', ' num ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─────────────────────────────────────────────
# 3. EDA PLOTS
# ─────────────────────────────────────────────

def plot_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    counts = df['label'].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=['#E74C3C', '#2ECC71'], edgecolor='white', width=0.5)
    axes[0].set_title('Class Distribution', fontweight='bold')
    axes[0].set_xlabel('Label'); axes[0].set_ylabel('Count')
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold')

    for label, color in [('spam', '#E74C3C'), ('ham', '#2ECC71')]:
        axes[1].hist(df[df['label'] == label]['text_length'],
                     bins=25, alpha=0.65, color=color, label=label, edgecolor='white')
    axes[1].set_title('Text Length Distribution', fontweight='bold')
    axes[1].set_xlabel('Characters'); axes[1].legend()

    for label, color in [('spam', '#E74C3C'), ('ham', '#2ECC71')]:
        axes[2].hist(df[df['label'] == label]['word_count'],
                     bins=20, alpha=0.65, color=color, label=label, edgecolor='white')
    axes[2].set_title('Word Count Distribution', fontweight='bold')
    axes[2].set_xlabel('Words'); axes[2].legend()

    plt.suptitle('Exploratory Data Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('eda_plot.png', bbox_inches='tight')
    plt.show()
    print("  📊 EDA plot saved as eda_plot.png")


# ─────────────────────────────────────────────
# 4. TRAIN & EVALUATE
# ─────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test):
    models = {
        'Naive Bayes':         MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'Linear SVM':          LinearSVC(C=1.0, max_iter=2000, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            'model':     model,
            'Accuracy':  accuracy_score(y_test, preds),
            'Precision': precision_score(y_test, preds),
            'Recall':    recall_score(y_test, preds),
            'F1 Score':  f1_score(y_test, preds),
        }
        print(f"  ✅ {name:22s}  Acc={results[name]['Accuracy']:.3f}  "
              f"F1={results[name]['F1 Score']:.3f}")
    return results


def plot_comparison(results):
    metrics   = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    names     = list(results.keys())
    x         = np.arange(len(names))
    width     = 0.2
    colors    = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12']

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[n][metric] for n in names]
        ax.bar(x + i * width, vals, width, label=metric,
               color=color, alpha=0.85, edgecolor='white')

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylim(0, 1.12)
    ax.set_title('Model Comparison', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score')
    ax.legend()
    ax.axhline(0.9, color='gray', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig('model_comparison.png', bbox_inches='tight')
    plt.show()
    print("  📊 Comparison chart saved as model_comparison.png")


def plot_best_model(best_name, best_model, X_test, y_test):
    preds = best_model.predict(X_test)
    print(f"\n{'='*55}")
    print(f"  🏆 Best Model: {best_name}")
    print(f"{'='*55}")
    print(classification_report(y_test, preds, target_names=['Ham', 'Spam']))

    cm = confusion_matrix(y_test, preds)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
                ax=axes[0], linewidths=0.5)
    axes[0].set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
    axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')

    if hasattr(best_model, 'predict_proba'):
        proba = best_model.predict_proba(X_test)[:, 1]
    else:
        proba = best_model.decision_function(X_test)

    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    color = '#3498DB'
    axes[1].plot(fpr, tpr, color=color, lw=2, label=f'AUC = {auc:.3f}')
    axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.4)
    axes[1].fill_between(fpr, tpr, alpha=0.1, color=color)
    axes[1].set_title('ROC Curve', fontweight='bold')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('best_model_eval.png', bbox_inches='tight')
    plt.show()
    print("  📊 Evaluation plot saved as best_model_eval.png")


# ─────────────────────────────────────────────
# 5. LIVE PREDICTION
# ─────────────────────────────────────────────

def predict_email(text, model, vectorizer):
    cleaned = clean_text(text)
    vector  = vectorizer.transform([cleaned])
    pred    = model.predict(vector)[0]
    label   = '🚨 SPAM' if pred == 1 else '✅ HAM '
    if hasattr(model, 'predict_proba'):
        conf = model.predict_proba(vector)[0][pred]
        print(f"  {label}  ({conf:.1%} confidence)")
    else:
        print(f"  {label}")
    print(f"  → \"{text[:75]}...\"\n" if len(text) > 75 else f"  → \"{text}\"\n")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("   📧  Spam Email Detector — Scikit-learn")
    print("="*55)

    # Build dataset
    print("\n[1/5] Building dataset...")
    df = build_dataset()
    df['clean_text'] = df['text'].apply(clean_text)
    print(f"  Total samples : {len(df)}  |  Spam: {(df.label=='spam').sum()}  Ham: {(df.label=='ham').sum()}")

    # EDA
    print("\n[2/5] Generating EDA plots...")
    plot_eda(df)

    # Feature extraction
    print("\n[3/5] Extracting TF-IDF features...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label_num'],
        test_size=0.2, random_state=42, stratify=df['label_num']
    )
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                            stop_words='english', sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)
    print(f"  Feature matrix : {X_train_tfidf.shape}")

    # Train
    print("\n[4/5] Training models...")
    results = train_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
    plot_comparison(results)

    # Best model evaluation
    print("\n[5/5] Evaluating best model...")
    best_name  = max(results, key=lambda k: results[k]['F1 Score'])
    best_model = results[best_name]['model']
    plot_best_model(best_name, best_model, X_test_tfidf, y_test)

    # Live demo
    print("\n" + "="*55)
    print("   🔍 Live Prediction Demo")
    print("="*55 + "\n")
    test_emails = [
        "Congratulations! You've won $5,000. Click here to claim your prize!",
        "Hi Sarah, the meeting is rescheduled to Monday at 10am. Please confirm.",
        "URGENT: Your bank account has been locked. Verify your identity now!",
        "Thanks for submitting the report. I'll review it by end of day.",
        "Buy cheap meds online! No prescription required. Best prices guaranteed!",
        "The quarterly figures are ready. Can we schedule a review call this week?",
    ]
    for email in test_emails:
        predict_email(email, best_model, tfidf)

    print("✅ Done! Charts saved as PNG files in the current directory.\n")


if __name__ == "__main__":
    main()
