# AI Resume Analyzer

AI Resume Analyzer is a Python application that evaluates a resume against a target job role using a Groq-hosted large language model and semantic embeddings.

It provides:

- An overall resume score
- Key strengths
- Areas for improvement
- Missing skills
- Personalized suggestions
- A Streamlit-based interactive interface

The project combines LLM-based resume analysis with Hugging Face embeddings to rank recommendations and calculate the final role-relevance score.

## Features

- Upload PDF or DOCX resumes through Streamlit
- Analyze resumes for a user-defined job role
- Split long resumes into manageable text chunks
- Validate LLM responses with Pydantic
- Aggregate insights from multiple resume sections
- Remove repeated or highly similar recommendations
- Rank recommendations by relevance to the target role
- Calculate a combined score from LLM analysis and semantic similarity
- Provide a command-line interface for quick analysis

## How It Works

```text
Resume (PDF/DOCX)
        |
        v
Document Loader
        |
        v
Text Chunking
        |
        v
Groq LLM Analysis
        |
        v
Pydantic Validation
        |
        v
Result Aggregation
        |
        v
Hugging Face Embeddings
        |
        v
Final Resume Score and Recommendations
```

### Analysis pipeline

1. The PDF or DOCX resume is loaded and converted into plain text.
2. The text is divided into overlapping chunks.
3. Each chunk is evaluated by `openai/gpt-oss-120B` hosted by Groq.
4. The model returns a structured score, strengths, weaknesses, missing skills, and suggestions.
5. Pydantic validates each response and filters invalid results.
6. Recommendations from all chunks are combined and deduplicated.
7. The Hugging Face `sentence-transformers/all-MiniLM-L6-v2` model ranks recommendations by similarity to the job role.
8. The final score combines the average LLM score with resume-to-role semantic similarity.

### Score calculation

The application uses the following formula:

```text
Final Score = (Average LLM Score x 0.70) +
              (Semantic Similarity x 100 x 0.30)
```

The final value is converted to an integer and presented on a scale from `0` to `100`.

## Technology Stack

| Category | Technology |
| --- | --- |
| Interface | Streamlit |
| LLM framework | LangChain |
| LLM provider | Groq |
| Embeddings | Hugging Face Sentence Transformers |
| Embedding model | `all-MiniLM-L6-v2` |
| Document parsing | PyPDF, python-docx |
| Validation | Pydantic |
| Environment variables | python-dotenv |
| Text splitting | LangChain text splitters |
| Similarity | scikit-learn cosine similarity |
| Language | Python 3.12 |

## Project Structure

```text
AI-Resume Analyzer/
|-- app/
|   |-- __init__.py
|   |-- aggregator.py       # Combines, ranks, and deduplicates results
|   |-- analyzer.py         # Builds prompts and analyzes text chunks
|   |-- config.py           # Model and chunk configuration
|   |-- embeddings.py       # Resume and job-role embedding score
|   |-- llm.py              # Groq language model initialization
|   |-- loader.py           # PDF and DOCX document loading
|   |-- schemas.py          # Pydantic response schema
|   `-- splitter.py         # Resume text chunking
|-- data/                   # Uploaded and sample PDF resumes
|-- main.py                 # Command-line entry point
|-- streamlit.py            # Streamlit web application
|-- requirements.txt        # Python dependencies
|-- .env                    # API key configuration, excluded from Git
`-- .gitignore
```

## Prerequisites

- Python 3.10 or later
- A Groq API key
- Internet access for model downloads and Groq API requests

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Benarjeechowdary/AI-Resume-Analyzer.git
cd AI-Resume-Analyzer
```

2. Create and activate a virtual environment:

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

`python-dotenv` loads this file when the application starts. Never commit `.env` or your API key to source control.

You can obtain a Groq API key from the [Groq Console](https://console.groq.com/).

## Running the Streamlit Application

From the project root, run:

```bash
streamlit run streamlit.py
```

Open the local URL displayed by Streamlit, then:

1. Upload a PDF or DOCX resume.
2. Enter the target job role.
3. Select **Analyze Resume**.
4. Review the score, strengths, weaknesses, missing skills, and recommendations.

## Running the Command-Line Interface

The command-line entry point currently analyzes a fixed resume and target role:

- Resume: `data/Benarjee_nalluri.pdf`
- Job role: `ML Engineer`

Run:

```bash
python main.py
```

The result is printed as formatted JSON.

To analyze a different resume or role, update `file_path` and `job_role` in `main.py`.

## Configuration

The default configuration is defined in `app/config.py`:

```python
GROQ_MODEL = "openai/gpt-oss-120B"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
embed_model = "sentence-transformers/all-MiniLM-L6-v2"
```

Adjust these values if you need a different Groq model, chunk size, overlap, or embedding model.

## LLM Response Format

Each resume chunk is expected to produce a validated object with this structure:

```json
{
  "score": 75,
  "strengths": ["Strength 1", "Strength 2", "Strength 3"],
  "weaknesses": ["Weakness 1", "Weakness 2", "Weakness 3"],
  "missing": ["Missing skill 1", "Missing skill 2", "Missing skill 3"],
  "suggestions": ["Suggestion 1", "Suggestion 2", "Suggestion 3"]
}
```

The score must be between `0` and `95`. Invalid or failed chunk responses are ignored during aggregation.

## Supported File Formats

- PDF: `.pdf`
- Microsoft Word: `.docx`

PDF files are loaded with `PyPDFLoader`, and DOCX files are loaded with `Docx2txtLoader`.

## Troubleshooting

### `GROQ_API_KEY` is missing

Ensure `.env` exists in the project root and contains:

```env
GROQ_API_KEY=your_groq_api_key
```

Restart the application after adding or changing the key.

### No valid LLM responses

This can occur if:

- The Groq API key is invalid or missing
- The selected model is unavailable
- The resume text is empty or unreadable
- The API request exceeds quota or rate limits

Try a text-readable PDF or DOCX file and confirm the Groq model and account status.

### Unicode output errors

When running the command-line application in Windows terminals with a limited code page, use UTF-8 output where possible:

```powershell
$env:PYTHONUTF8="1"
python main.py
```

## Privacy and Security

- Uploaded resumes are stored in the local `data/` directory.
- The Groq API receives the resume text sent for analysis.
- Do not upload confidential information unless its use is authorized.
- Keep `.env` private and never commit API credentials.
- Review the LLM provider's data-processing terms before using the application with sensitive candidate data.

## Known Limitations

- Resume quality depends on the PDF or DOCX extraction result.
- Scanned PDFs require OCR before text extraction.
- The default command-line entry point is not interactive.
- Every text chunk may trigger a separate LLM request.
- Recommendations are generated by a probabilistic model and should not replace human recruiter judgment.
- No automated test suite is currently included.

## Future Improvements

- Add automated unit and integration tests
- Support configuration from Streamlit and command-line arguments
- Add OCR support for scanned resumes
- Stream or cache LLM responses
- Add ATS keyword coverage and section-level analysis
- Provide downloadable analysis reports
- Persist resume and analysis history
- Add authentication and per-user upload isolation
- Support additional document formats

## Contributing

Contributions are welcome:

1. Fork the repository.
2. Create a feature branch.
3. Make focused changes.
4. Test the Streamlit and command-line flows.
5. Submit a pull request.

## License

No license file is currently included. Add a license before distributing or commercially using this project.