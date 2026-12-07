# Chat with Your Data

A Streamlit prototype that retrieves passages from a local text file with Chroma and FastEmbed, then asks a Hugging Face hosted Qwen model to answer using that context.

![Streamlit chat interface](streamlit.png)

## Run the sample

1. From the repository root, install dependencies with `python -m pip install -r requirements.txt`.
2. Add `HUGGINGFACEHUB_API_TOKEN` to a local `.env` file. The token needs access to the configured inference model.
3. Create a `data/` folder and copy the bundled [facts.txt](facts.txt) into it as `data/facts.txt`.
4. Run `python reset_database.py` to build the local index, then run `streamlit run 6_streamlit_app.py`.
5. Ask a question about a topic in the sample file and check the answer against the original text.

The [indexer](reset_database.py) chunks the source and rebuilds `db/chroma_fastembed`. The [app](6_streamlit_app.py) reads that index at query time. The reset command replaces the generated index, so keep source documents separately.
