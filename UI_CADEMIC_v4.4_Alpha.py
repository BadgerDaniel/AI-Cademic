import json

import streamlit as st
from openai import OpenAI
from pinecone import Pinecone

# Settings. Secrets come from Streamlit (.streamlit/secrets.toml locally, the app's
# Secrets tab on Streamlit Cloud). Only the two API keys are required.
EMBED_MODEL = "text-embedding-3-small"  # must match the model the index was built with
INDEX_NAME = "ai-cademic"
TOP_K = 5          # matches fetched from Pinecone
CONTEXT_K = 3      # of those, how many are passed to the LLM
# gpt-3.5-turbo was shut down on 2026-10-23; OpenAI lists gpt-5.6-terra as its replacement.
# Override with `chat_model = "..."` under [openai] in secrets, no code change needed.
DEFAULT_CHAT_MODEL = "gpt-5.6-terra"

INSTRUCTIONS = (
    "You are an academic researcher who must answer other researchers' questions on "
    "complicated text they have not read. You will be provided with context from the text "
    "to help answer their questions. HOWEVER! Only use the context if it is relevant to "
    "answering the question. If it is not, mention that the information found did not "
    "satisfy the need of the user. The user asking the question has likely not seen the "
    "context, so adjust your answer accordingly. Do not say 'Based on the context provided.' "
    "If you do not know an answer, do not extrapolate. Tell the user that you don't know and "
    "provide guidance on how to possibly find an answer somewhere else. Don't make anything up."
)


@st.cache_resource
def load_resources():
    """
    Build the API clients and load the chunk text once per server process. Streamlit
    re-runs this whole script on every interaction; without the cache, each click
    re-read the 1.8 MB JSON file and made a Pinecone network call to resolve the index.
    """
    client = OpenAI(api_key=st.secrets["openai"]["api_key"])
    index = Pinecone(api_key=st.secrets["pinecone"]["api_key"]).Index(INDEX_NAME)
    with open("dicembed.json", encoding="utf-8") as f:
        dic_embed = json.load(f)
    return client, index, dic_embed


def get_embedding(client, text):
    return client.embeddings.create(input=[text], model=EMBED_MODEL).data[0].embedding


def retrieve_context(client, index, dic_embed, question):
    result = index.query(
        vector=get_embedding(client, question),
        top_k=TOP_K,
        include_values=False,  # the vectors themselves aren't used; skipping them cuts ~45 KB per query
    )
    # Skip any ID missing from the dict rather than crashing on it.
    texts = [str(dic_embed[m.id]) for m in result.matches if m.id in dic_embed]
    return "\n\n".join(texts[:CONTEXT_K])


def get_llm_answer(client, question, context):
    model = st.secrets["openai"].get("chat_model", DEFAULT_CHAT_MODEL)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"Question: {question}\n\nContext from the papers:\n{context}"},
        ],
        max_completion_tokens=2000,
    )
    return response.choices[0].message.content.strip()


def process_text(question):
    client, index, dic_embed = load_resources()
    context = retrieve_context(client, index, dic_embed, question)
    return get_llm_answer(client, question, context)


def main():
    st.title("AI-CADEMIC")

    prompt = """Hi, I'm AI-CADEMIC.
    Your go-to assistant for querying academic articles on generative AI.

    Ask me a question about generative AI.
    I'll provide you with insights from relevant academic materials :)
    """

    user_input = st.text_area(prompt)

    if st.button("Submit"):
        if not user_input.strip():
            st.warning("Please type a question first.")
            return
        with st.spinner("Racking my brain.."):
            try:
                response = process_text(user_input.strip())
            except Exception as e:  # show a readable message instead of a traceback
                st.error(f"Sorry, something went wrong while answering: {type(e).__name__}: {e}")
                return
        st.write("Response: ", response)


if __name__ == "__main__":
    main()
