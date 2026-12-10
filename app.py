import hashlib
import streamlit as st
from rag import extract, build_index, answer

st.set_page_config(page_title='LocalDoc AI', page_icon='📄', layout='wide')
st.title('📄 LocalDoc AI')
st.caption('Private, local PDF question answering • Ollama + FAISS')

with st.sidebar:
    st.header('Document workspace')
    files = st.file_uploader('Upload PDFs', type=['pdf'], accept_multiple_files=True)
    model = st.selectbox('Local model', ['llama3.2:3b', 'llama3.2:1b'])
    fingerprint = tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in files)
    if st.session_state.get('fingerprint') != fingerprint:
        for key in ['index', 'chunks', 'messages']:
            st.session_state.pop(key, None)
        st.session_state.fingerprint = fingerprint
    if st.button('Index documents', disabled=not files, type='primary'):
        try:
            with st.spinner('Extracting and embedding text locally…'):
                chunks = extract(files)
                index = build_index(chunks)
                st.session_state.update(chunks=chunks, index=index, messages=[])
            st.success(f'Indexed {len(chunks)} text chunks.')
        except Exception as exc:
            st.error(f'Indexing failed: {exc}. Check Ollama and your PDF files.')
    if st.button('Clear chat'):
        st.session_state.messages = []
    st.caption('Files and embeddings stay in this local session. No cloud AI API is used.')

def show_sources(sources):
    with st.expander('Retrieved source excerpts'):
        for i, chunk in enumerate(sources, 1):
            st.text(f'[{i}] {chunk.source} — page {chunk.page}')
            st.write(chunk.text)

if 'index' not in st.session_state:
    st.info('Upload one or more text-based PDFs, then select Index documents.')
else:
    st.session_state.setdefault('messages', [])
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['text'])
            if msg.get('sources'):
                show_sources(msg['sources'])
    question = st.chat_input('Ask a question about your documents')
    if question:
        st.session_state.messages.append({'role': 'user', 'text': question})
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Searching documents and generating an answer…'):
                    response, sources = answer(question, st.session_state.chunks, st.session_state.index, model)
                st.markdown(response)
                show_sources(sources)
                st.session_state.messages.append({'role': 'assistant', 'text': response, 'sources': sources})
            except Exception as exc:
                st.error(f'Answer generation failed: {exc}. Check that Ollama is running and the model is installed.')
