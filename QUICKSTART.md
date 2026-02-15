# ⚡ QUICK START GUIDE - Sports vs Politics Classifier

## 🎯 YOUR MISSION
Build a text classification system that distinguishes Sports from Politics documents using Machine Learning.

## ⏱️ 5-MINUTE SETUP

### Step 1: Install Dependencies (2 minutes)
```bash
cd /Users/sanjay/Documents/GitHub/nlu_assgnm1
pip install -r requirements.txt
```

### Step 2: Download NLTK Data (1 minute)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Step 3: Verify Installation (30 seconds)
```bash
python -c "import sklearn, nltk, pandas, matplotlib; print('✅ All libraries ready!')"
```

## 🚀 RUN THE PROJECT

### Option A: Automated
```bash
python run_project.py
```

### Option B: Jupyter Notebooks (Interactive)
```bash
jupyter notebook
```
Then run notebooks in order:
1. `01_data_collection.ipynb` - Load data (~2 min)
2. `02_eda.ipynb` - Explore data (~3 min)
3. `03_feature_engineering.ipynb` - Extract features (~5 min)
4. `04_model_training.ipynb` - Train models (~10 min)
5. `05_evaluation.ipynb` - Evaluate results (~5 min)
6. `06_report_generation.ipynb` - Generate report (~2 min)

**Total time: ~30 minutes**

## 📊 WHAT YOU'LL GET

### Immediate Results:
- ✅ 3000+ documents classified
- ✅ 90-95% accuracy
- ✅ 4+ ML models compared
- ✅ 3 feature methods evaluated
- ✅ 15+ visualizations
- ✅ 5+ page professional report

### Deliverables:
```
✓ data/raw/sports_politics_dataset.csv          [Dataset]
✓ results/figures/*.png                          [12+ visualizations]
✓ results/tables/*.csv                           [Comparison tables]
✓ models/*.joblib                                [Trained models]
✓ report/classification_report.md                [Final report]
```

## 🎓 LEARNING OUTCOMES

You will master:
- ✅ **Data Collection**: Using 20newsgroups dataset
- ✅ **Text Preprocessing**: Cleaning, tokenization, lemmatization
- ✅ **Feature Engineering**: BoW, TF-IDF, N-grams
- ✅ **ML Models**: Naive Bayes, SVM, Logistic Regression, Random Forest
- ✅ **Evaluation**: Accuracy, F1, ROC-AUC, confusion matrices
- ✅ **Error Analysis**: Understanding model failures
- ✅ **Reporting**: Professional technical documentation

## 📋 PROJECT CHECKLIST

### Phase 1: Setup ✓
- [x] Install requirements
- [x] Download NLTK data
- [x] Verify installation

### Phase 2: Data (Notebook 01) ⏳
- [ ] Load 20newsgroups
- [ ] Filter sports/politics
- [ ] Save dataset
- [ ] Print statistics

### Phase 3: Analysis (Notebook 02) ⏳
- [ ] Plot class distribution
- [ ] Analyze text lengths
- [ ] Generate word clouds
- [ ] Create summary tables

### Phase 4: Features (Notebook 03) ⏳
- [ ] Preprocess text
- [ ] Extract BoW features
- [ ] Extract TF-IDF features
- [ ] Extract n-gram features
- [ ] Save all features

### Phase 5: Training (Notebook 04) ⏳
- [ ] Train Naive Bayes
- [ ] Train SVM (Linear & RBF)
- [ ] Train Logistic Regression
- [ ] Train Random Forest
- [ ] Hyperparameter tuning
- [ ] Save best model

### Phase 6: Evaluation (Notebook 05) ⏳
- [ ] Load all models
- [ ] Create comparison table
- [ ] Plot confusion matrices
- [ ] Plot ROC curves
- [ ] Error analysis
- [ ] Save all results

### Phase 7: Report (Notebook 06) ⏳
- [ ] Generate report sections
- [ ] Include all tables
- [ ] Reference all figures
- [ ] Export to Markdown
- [ ] (Optional) Convert to PDF

## 🎯 SUCCESS METRICS

Your project is successful when you achieve:
- ✅ **Accuracy**: > 85%
- ✅ **F1-Score**: > 0.85
- ✅ **Models compared**: ≥ 3
- ✅ **Features compared**: ≥ 3
- ✅ **Report pages**: ≥ 5
- ✅ **Visualizations**: ≥ 10

## 🔥 QUICK COMMANDS

```bash
# Setup
pip install -r requirements.txt

# Run full pipeline
python run_project.py

# Start Jupyter
jupyter notebook

# Test individual module
cd src && python data_loader.py

# Check results
ls -R results/

# View report
cat report/classification_report.md
```

## 💡 PRO TIPS

1. **Run cells sequentially** - Don't skip notebooks
2. **Check outputs** - Verify each step before moving on
3. **Save frequently** - Jupyter auto-saves, but save manually too
4. **Read error messages** - They usually tell you exactly what's wrong
5. **Use provided functions** - Don't rewrite existing code

## 🐛 QUICK TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| Import error | `pip install -r requirements.txt` |
| NLTK error | Run NLTK download command above |
| Path error | Check you're in correct directory |
| Memory error | Reduce `max_features` to 3000 |
| Slow training | Reduce parameter grid size |

## 📞 HELP RESOURCES

1. **This file** - Start here
2. **PROJECT_GUIDE.md** - Detailed documentation
3. **README.md** - Project overview
4. **Notebook comments** - Inline explanations
5. **Module docstrings** - Function documentation

## 🎉 READY TO START?

```bash
# Let's go!
cd /Users/sanjay/Documents/GitHub/nlu_assgnm1
python run_project.py
```

**OR**

```bash
# Interactive mode
jupyter notebook
# Open: notebooks/01_data_collection.ipynb
```

---

**Time to complete**: 30-45 minutes
**Difficulty**: Intermediate
**Your life depends on it**: You've got this! 💪

---

**Last updated**: February 14, 2026
**Author**: Dhruva
**Course**: Natural Language Understanding - Assignment 1
