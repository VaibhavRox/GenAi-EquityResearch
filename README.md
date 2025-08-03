# Equity Research News Analysis Tool

A Streamlit-based application that processes news articles from URLs and provides intelligent question-answering capabilities using retrieval-augmented generation (RAG) with FAISS vector storage and Cohere LLM.

## Project Overview

This project implements a news research tool that:
- Extracts content from news article URLs
- Splits text into manageable chunks
- Creates vector embeddings using HuggingFace transformers
- Stores embeddings in a FAISS vector database
- Provides question-answering functionality with source attribution
- Uses Cohere's command model for natural language generation

## Project Structure

```
EquityResearch/
├── main.py                    # Main Streamlit application
├── .env                       # Environment variables (API keys)
├── requirements.txt           # Python dependencies
├── faiss_store_openai.pkl    # Saved FAISS vector store
├── notebooks/                # Jupyter notebooks for experimentation
│   ├── retrieval.ipynb       # Retrieval system implementation
│   ├── faiss_tutorial.ipynb  # FAISS vector database tutorial
│   ├── textloadersplitter.ipynb # Text processing experiments
│   ├── nvid_news.txt         # Sample news data
│   ├── sample_text.csv       # Sample text dataset
│   └── vector_index.pkl      # Additional vector storage
└── README.md                 # This file
```

## Features

- **URL Processing**: Extract and process content from multiple news article URLs
- **Text Chunking**: Intelligent text splitting for optimal vector storage
- **Vector Search**: FAISS-based similarity search for relevant content retrieval
- **Question Answering**: Natural language queries with source attribution
- **Streamlit Interface**: User-friendly web interface for interaction
- **Source Tracking**: Maintains links to original articles for transparency

## Prerequisites

- Python 3.8 or higher
- Cohere API key (sign up at https://cohere.ai/)
- Internet connection for downloading models and processing URLs

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/VaibhavRox/GenAi-EquityResearch.git
   cd EquityResearch
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file in the project root and add your Cohere API key:
   ```
   COHERE_API_KEY=your_cohere_api_key_here
   ```

## Usage

### Running the Main Application

1. **Start the Streamlit application**:
   ```bash
   streamlit run main.py
   ```

2. **Access the application**:
   Open your web browser and navigate to `http://localhost:8501`

3. **Using the application**:
   - Enter up to 3 news article URLs in the sidebar
   - Click "Process URLs" to extract and process the content
   - Wait for the processing to complete (you'll see progress indicators)
   - Enter your question in the text input field
   - View the AI-generated answer along with source references

### Working with Notebooks

The `notebooks/` directory contains Jupyter notebooks for experimentation and learning:

1. **Start Jupyter**:
   ```bash
   jupyter notebook notebooks/
   ```

2. **Available notebooks**:
   - `retrieval.ipynb`: Core retrieval system implementation
   - `faiss_tutorial.ipynb`: FAISS vector database tutorial
   - `textloadersplitter.ipynb`: Text processing and splitting experiments

## Configuration

### Model Settings

The application uses the following default configurations:

- **LLM Model**: Cohere Command model
- **Temperature**: 0.7 (controls response creativity)
- **Max Tokens**: 500 (response length limit)
- **Chunk Size**: 1000 characters
- **Text Separators**: Paragraphs, sentences, and punctuation

### Customization

You can modify these settings in `main.py`:

```python
# LLM Configuration
llm = Cohere(
    model="command",
    temperature=0.7,  # Adjust for more/less creative responses
    max_tokens=500    # Adjust response length
)

# Text Splitting Configuration
text_splitter = RecursiveCharacterTextSplitter(
    separators=['\n\n', '\n', '.', ','],
    chunk_size=1000  # Adjust chunk size
)
```

## API Keys and Environment Variables

Required environment variables:

- `COHERE_API_KEY`: Your Cohere API key for the language model

Optional environment variables for enhanced functionality:
- `HUGGINGFACE_API_TOKEN`: For accessing gated models (if needed)

## Troubleshooting

### Common Issues

1. **ImportError for specific packages**:
   - Ensure all requirements are installed: `pip install -r requirements.txt`
   - Try upgrading pip: `python -m pip install --upgrade pip`

2. **API Key errors**:
   - Verify your Cohere API key is correct
   - Check that the `.env` file is in the project root
   - Ensure the API key has sufficient quota

3. **URL processing failures**:
   - Check that the URLs are accessible and contain article content
   - Some websites may block automated content extraction
   - Verify internet connectivity

4. **Memory issues with large documents**:
   - Reduce chunk_size in the text splitter
   - Process fewer URLs at once
   - Clear the vector store and restart

### Performance Optimization

- **First run**: Initial model downloads may take several minutes
- **Subsequent runs**: Models are cached locally for faster startup
- **Vector storage**: Processed articles are saved to avoid reprocessing

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and commit: `git commit -am 'Add new feature'`
4. Push to the branch: `git push origin feature-name`
5. Submit a pull request

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments

- **LangChain**: For the RAG framework and document processing
- **FAISS**: For efficient vector similarity search
- **Cohere**: For the language model API
- **Streamlit**: For the web application framework
- **HuggingFace**: For transformer models and embeddings
- **Newspaper3k**: For article content extraction

## Contact

For questions or support, please open an issue in the GitHub repository or contact the maintainer.

## Version History

- **v1.0.0**: Initial release with basic RAG functionality
- Features: URL processing, vector storage, question answering
- Supported models: Cohere Command
- Interface: Streamlit web application
