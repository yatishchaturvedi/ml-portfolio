# NLP: Blog Author Attribute Classification

## Overview

A Natural Language Processing project that performs multi-label text classification on the Blog Authorship Corpus (600K+ posts from 19K+ bloggers) to predict author demographics and topics from blog text.

## Problem Statement

Given raw blog text, predict multiple author attributes simultaneously — including gender, age group, and topic category. This is a multi-label classification problem requiring text preprocessing, feature extraction, and model building at scale.

## Techniques Used

- Text preprocessing: tokenization, stopword removal, lemmatization
- HTML parsing with BeautifulSoup
- TF-IDF and Bag-of-Words vectorization
- Multi-label classification strategies
- NLTK for linguistic feature extraction
- Model evaluation with label-wise metrics

## Tech Stack

`Python` `NLTK` `BeautifulSoup` `scikit-learn` `Pandas` `NumPy` `Matplotlib` `Seaborn`

## Key Results

- End-to-end NLP pipeline from raw HTML blog text to predictions
- Multi-label classification across demographic and topical dimensions
- Analysis of linguistic patterns that correlate with author attributes
