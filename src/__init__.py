"""RAG pipeline package. Imported modules: loaders, chunking, embeddings, vectorstore,
retrieval, prompts, llm, chain, evaluation, plotting."""
import warnings

# langchain-community prints a "being sunset" notice on import; its document loaders
# still work and are what the assignment asks for, so keep the console readable.
warnings.filterwarnings("ignore", message=r".*langchain-community.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*legacy embedding function config.*")
