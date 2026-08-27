# 📰 Fake News Detection System

A machine-learning based **Fake News Detection System** built with Python, Scikit-learn, Pandas, and Streamlit.

## Features

- Enter a news headline or article text
- Predict whether the text is likely **Real** or **Fake**
- Display prediction confidence
- Show model information
- Provide basic text statistics
- Clean Streamlit interface
- Uses a CSV dataset for training

## Project Structure

```text
Fake_News_Detection_System/
├── app.py
├── requirements.txt
├── fake_news_dataset.csv
└── README.md
```

## Installation

Open the project folder in VS Code and run:

```bash
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

## Machine Learning

The project uses:

- **TF-IDF Vectorizer** for converting text into numerical features
- **Logistic Regression** for classification

The dataset included with this project is a **synthetic educational dataset** created for demonstration purposes. It should not be treated as a database of verified real-world news.

## Important Note

A machine-learning classifier cannot establish whether a real-world news story is actually true. This project demonstrates text classification and should be used as an academic/demo system rather than a fact-checking authority.

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
