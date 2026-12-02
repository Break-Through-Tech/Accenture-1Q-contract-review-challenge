# Accenture 1Q Contract Review Challange

> 💡 **Note for the team:** This is just a template. Update the above title with your AI Studio Challenge Project name. Remove all guidance notes and example text in this template and populate this README with your own content. You can work on this README throughout AI Studio, and get feedback from your AI Studio Coach and Challenge Advisor before finalizing it.  

---

### 👥 **Team Members**

| Name                | GitHub Handle | Contribution                                                             |
|------------------   |---------------|--------------------------------------------------------------------------|
| Aidan Jiang         | @ajiang05     | TBA            |
| Bat-Orgil Erdenebat | @BatOrgil7    | TBA  |
| Timage Abubakar     | @noriacha     | TBA                 |
| Vrielle Guevarra    | @vrigue       | TBA  |
| Chris Park          | @chrispark    | TBA           |

---

## 🎯 **Project Highlights**

**Example:**

- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

```powershell
git clone https://github.com/Break-Through-Tech/Accenture-1Q-contract-review-challenge.git
cd Accenture-1Q-contract-review-challenge
python -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Start the interactive dashboard from the repository root:

```bash
streamlit run app.py
```

The dashboard can prepare training data, train and evaluate the transformer,
or process a contract end to end with one action. Contract uploads support TXT,
searchable PDF, DOCX, and legacy DOC (with `antiword` installed). Training is
intended for a Colab GPU.

The CUAD dataset is committed in `data/cuad/`. Put a trained model run from the
shared Drive at `models/distilroberta-cuad/`, then run a contract end to end:

```powershell
python -m src.pipeline run --cuad test:0 --report     # a CUAD test contract
python -m src.pipeline run --file my_contract.txt --report
```

Results go to `results/cuad_results.db`, and the review reports go to
`results/reports/`. See **[docs/PIPELINE.md](docs/PIPELINE.md)** for each stage,
the DB tables, the report contents, Colab, and tests (`python -m pytest`).

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
