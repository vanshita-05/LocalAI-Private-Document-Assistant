# LocalAI — Private Document Assistant

A local PDF question-answering prototype for the AI and Data Science Intern assignment.

## Model and hardware
- Model: `Phi-3-mini-4k-instruct.Q4_0.gguf` (3.8B parameters; under the 4B limit)
- Runtime: GPT4All Python package, CPU mode
- Retrieval: TF-IDF over page-level text
- Interface: Streamlit
- Evidence: displays retrieved PDF page numbers and page text

**Honest limitation:** The first launch downloads the model (roughly a few GB, depending on the model file). Internet is needed only for setup/model download. Model inference and PDF question answering run locally after download. Do not claim the app was tested successfully unless you run it.

## Run on Windows 10
1. Install Anaconda or Python 3.11.
2. Open Anaconda Prompt and run:
   ```bat
   conda create -n localai python=3.11 -y
   conda activate localai
   cd path\to\LocalAI_Assignment_Submission
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. On first use, GPT4All downloads the model into the `models` folder. Keep the laptop connected to the internet until it finishes.
4. Upload a text-based public curriculum PDF (40+ pages). Ask a question. The app shows its retrieved page evidence.

## Evaluation protocol
Use `data/evaluation_questions.csv` for the 25 questions (10 easy, 10 hard, 5 out-of-document).
For each question, record:
- Correct = 1 only if the answer is supported by the document and answers the question.
- Hallucination = 1 if any material claim is unsupported or contradicted.
- Response time = seconds displayed by the app.
- RAM = process RAM after response, in MB.

Run the baseline with `top_k=3`. Then change exactly one setting to `top_k=5` and repeat the same 25 questions. This is the controlled change (retrieval breadth). Calculate accuracy = correct / 25 × 100; hallucination rate = hallucinated answers / 25 × 100; average response time = mean of measured seconds. Keep results blank until measured. The app reports process RAM, not whole-system RAM.

## Important evaluation notes
- This is a prototype using one page as one retrieval unit. It is not a production-grade RAG system.
- TF-IDF retrieval score is not answer accuracy.
- Out-of-document questions should receive the explicit abstention response. Mark them correct only if the model abstains rather than guessing.
- Scanned PDFs may need OCR; this version expects selectable text.
- Model output may be wrong. Manually verify every answer against the cited page.

## Repository contents
- `app.py`: Streamlit assistant
- `data/evaluation_questions.csv`: 25-question test set
- `data/university_scoring.csv`: preliminary public-data desk-screening of 25 private universities
- `data/evaluation_template.csv`: blank before/after results template
- `pitch_script.txt`: 3-minute pitch
- `tools_time_week1.txt`: one-page tools/time/week-one note
- `university_scoring_methodology.txt`: scoring rubric and limitations
