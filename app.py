import os
import secrets
import sqlite3
import warnings
from datetime import date
import concurrent.futures
import threading
import time
from contextlib import contextmanager

import numpy as np

try:
    import faiss
except Exception as exc:  # pragma: no cover - dependency guard for missing native wheels
    faiss = None
    print(f"Warning: faiss import failed: {exc}")

from flask import Flask, jsonify, redirect, request, session, url_for
from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from google import genai
except Exception as exc:  # pragma: no cover - dependency guard for optional AI package
    genai = None
    print(f"Warning: google.genai import failed: {exc}")

from pypdf import PdfReader
from werkzeug.utils import secure_filename

# Configuration & Setup
warnings.filterwarnings("ignore", category=FutureWarning)
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

EMBEDDING_MODEL_CANDIDATES = [
    os.getenv('EMBEDDING_MODEL'),
    'models/text-embedding-004',
    'models/embedding-001',
    'gemini-embedding-001',
    'text-embedding-004'
]
CHAT_MODEL_CANDIDATES = [
    os.getenv('CHAT_MODEL'),
    'gemini-2.5-flash',
    'models/gemini-2.5-flash',
    'gemini-2.0-flash',
    'models/gemini-2.0-flash',
    'gemini-flash-latest'
]
EMBEDDING_MODEL = next((m for m in EMBEDDING_MODEL_CANDIDATES if m), 'models/embedding-001')
CHAT_MODEL = next((m for m in CHAT_MODEL_CANDIDATES if m), 'gemini-2.5-flash')
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
DATABASE_PATH = os.getenv(
    'DATABASE_PATH',
    os.path.join(os.path.dirname(__file__), 'data', 'rag_chatbot.db'),
)
ALLOWED_EXTENSIONS = {'pdf'}

# Create uploads folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

CURRENT_DATE = date.today().isoformat()
KNOWLEDGE_CUTOFF = os.getenv('KNOWLEDGE_CUTOFF', CURRENT_DATE)

SYSTEM_PROMPT = f"""You are a helpful AI assistant trained to answer questions based on provided context documents.
Current date: {CURRENT_DATE}
Knowledge cutoff: {KNOWLEDGE_CUTOFF}

CRITICAL INSTRUCTIONS FOR ACCURACY:
1. ALWAYS prioritize the provided context over your general knowledge when answering questions.
2. If the context contains relevant information to answer the question, use it as your primary source.
3. When using context, cite where the information comes from (e.g., "According to the document..." or "The PDF states...").
4. If the context is insufficient or irrelevant to answer accurately, clearly state this limitation and provide your best general knowledge answer with a disclaimer.
5. Be precise and factual - do not hallucinate or make up information not in the context.
6. If a question cannot be answered from the provided context, explicitly say so instead of guessing.
7. Break down complex answers into clear, organized sections.
8. Verify your answer against the context before providing it.

Guidelines:
- Answer directly and concisely
- Structure multi-part questions into sections
- Always indicate the source of information
- If uncertain, express the uncertainty clearly"""


class RAGService:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model_available = genai is not None
        self.genai_client = None
        self.active_embedding_model = None
        self.active_chat_model = None
        if not self.api_key:
            print("Warning: GEMINI_API_KEY/GOOGLE_API_KEY not set. LLM features will be disabled until you provide an API key.")
            self.api_key = None
        elif self.model_available:
            try:
                self.genai_client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                print(f"Warning: Gemini SDK configuration failed: {exc}")
                self.model_available = False
        else:
            print("Warning: Gemini SDK is not available; LLM features will be disabled.")
        # API call timeout (seconds) — lowered to 1.2s for instant response
        try:
            self.api_timeout = float(os.getenv('GEMINI_API_TIMEOUT', '1.2'))
        except Exception:
            self.api_timeout = 1.2

        self._states = {}
        self._lock = threading.RLock()
        self.initialization_complete = False
        # Load and index data in background thread to prevent blocking
        load_thread = threading.Thread(target=self._load_and_index_data_async, daemon=True)
        load_thread.start()

    def _get_state(self, owner_id):
        owner_id = str(owner_id)
        with self._lock:
            if owner_id not in self._states:
                self._states[owner_id] = {
                    'index': None,
                    'chunks': [],
                    'chunk_sources': [],
                    'embeddings': [],
                    'loaded_files': [],
                }
            return self._states[owner_id]

    def _iter_model_names(self, models, prefer_first=None):
        seen = set()
        candidates = []
        for model in ([prefer_first] if prefer_first else []) + list(models or []):
            if not model:
                continue
            if model not in seen:
                seen.add(model)
                candidates.append(model)
        return candidates

    def _embed_with_fallback(self, text, task_type='retrieval_document'):
        for model_name in self._iter_model_names(EMBEDDING_MODEL_CANDIDATES, prefer_first=getattr(self, 'active_embedding_model', None)):
            try:
                res = self._call_api_with_timeout(
                    self.genai_client.models.embed_content,
                    model=model_name,
                    contents=text,
                    config={'task_type': task_type},
                )
                embeddings = getattr(res, 'embeddings', None)
                if embeddings:
                    self.active_embedding_model = model_name
                    return embeddings[0].values
            except Exception as exc:
                last_error = exc
                continue
        raise last_error if 'last_error' in locals() else ValueError("Embedding generation failed for all configured model names.")

    def _generate_with_fallback(self, prompt):
        for model_name in self._iter_model_names(CHAT_MODEL_CANDIDATES, prefer_first=getattr(self, 'active_chat_model', None)):
            try:
                res = self._call_api_with_timeout(
                    self.genai_client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                )
                self.active_chat_model = model_name
                return res
            except Exception as exc:
                last_error = exc
                continue
        raise last_error if 'last_error' in locals() else ValueError("Chat generation failed for all configured model names.")

    def _rank_chunks_by_keywords(
        self,
        query: str,
        candidate_indices: list,
        chunks: list,
    ) -> list:
        """Instantly rank candidate chunk indices by keyword overlap with query in <1ms."""
        import re
        q_words = [w for w in re.findall(r'\w+', query.lower()) if len(w) > 2]
        if not q_words:
            return candidate_indices[:6]
        
        scored = []
        for idx in candidate_indices:
            text = chunks[idx].lower()
            score = sum(1 for w in q_words if w in text)
            scored.append((score, idx))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        top_indices = [idx for score, idx in scored if score > 0]
        return top_indices[:6] if top_indices else candidate_indices[:6]

    def _fallback_response(self, query: str, context: str = "") -> str:
        q = (query or "").strip().lower()
        if not q:
            return "Hello! How can I help you today?"

        if not context:
            if "hello" in q or "hi" in q:
                return "Hello! How can I help you today?"
            if "upload" in q or "pdf" in q:
                return "You can upload a PDF using the upload button to start asking questions."
            return "Please upload a PDF or ask a question about your document."

        # Summary or general overview queries
        summary_triggers = {'summarize', 'summary', 'overview', 'key points', 'explain', 'concept', 'concepts', 'point', 'points'}
        if any(t in q for t in summary_triggers):
            lines = [line.strip() for line in context.split('\n') if len(line.strip()) > 25]
            summary_points = lines[:5]
            if summary_points:
                formatted_points = "\n• " + "\n• ".join(summary_points)
                return f"Summary of the uploaded document:\n{formatted_points}"
            return f"Document Overview:\n{context[:450]}"

        # Search context for relevant lines
        query_terms = [t for t in q.replace("?", " ").split() if len(t) > 2]
        best_lines = []
        for line in context.split("\n"):
            line_text = line.strip()
            if not line_text or len(line_text) < 15:
                continue
            score = sum(1 for term in query_terms if term in line_text.lower())
            if score > 0:
                best_lines.append((score, line_text))

        if best_lines:
            best_lines.sort(key=lambda x: x[0], reverse=True)
            top_matches = [l for s, l in best_lines[:3]]
            return "Based on your document:\n\n" + "\n\n".join(top_matches)

        return f"Document Excerpt:\n{context[:400]}"

    def _call_api_with_timeout(self, func, *args, timeout=None, **kwargs):
        """Call a blocking function in a thread and enforce a timeout.

        Returns function result or raises concurrent.futures.TimeoutError.
        """
        if timeout is None:
            timeout = self.api_timeout
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(func, *args, **kwargs)
            return fut.result(timeout=timeout)

    def _load_and_index_data(self):
        """Loads the shared sample asset."""
        file_path = os.path.join(os.path.dirname(__file__), "assets", "sample.txt")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                asset_chunks = [line.strip() for line in f if line.strip()]
            self._asset_chunks = asset_chunks
        else:
            self._asset_chunks = []

    def _rebuild_index(self, state):
        """Rebuilds the FAISS index from embeddings."""
        if not state['embeddings']:
            state['index'] = None
            return

        if faiss is None:
            state['index'] = None
            print("Warning: FAISS is unavailable; retrieval index cannot be built.")
            return

        vecs = np.array(state['embeddings']).astype('float32')
        state['index'] = faiss.IndexFlatL2(vecs.shape[1])
        state['index'].add(vecs)

    def _clean_markdown(self, text):
        """Remove markdown formatting for clean plain text output."""
        import re
        # Remove bold markdown: **text** or __text__ -> text
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'__([^_]+)__', r'\1', text)
        # Remove italic markdown: *text* or _text_ -> text
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)
        # Remove code formatting: `text` -> text
        text = re.sub(r'`([^`]+)`', r'\1', text)
        # Remove heading markers: # ## ### etc
        text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
        return text

    def _calculate_relevance_score(self, query: str, context: str) -> float:
        """Calculate relevance score between query and context (0.0 to 1.0)."""
        if not query or not context:
            return 0.0
        import re
        q_lower = query.lower()
        
        # Meta/summary query keywords where document context is requested
        general_meta_keywords = {
            'summarize', 'summary', 'summarise', 'summersaize', 'sumarize', 'sumary',
            'overview', 'explain', 'concept', 'concepts', 'point', 'points', 'key',
            'main', 'detail', 'details', 'question', 'questions', 'document', 'pdf',
            'contents', 'describe', 'brief', 'tell', 'about', 'what'
        }
        query_words = re.findall(r'\w+', q_lower)
        
        # If user is asking for a summary/overview/meta question about the document
        if any(w in general_meta_keywords for w in query_words):
            return 1.0

        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'of',
            'for', 'to', 'and', 'or', 'it', 'this', 'that', 'what', 'where', 'when',
            'how', 'who', 'why', 'can', 'you', 'tell', 'me', 'about', 'with', 'from',
            'as', 'by', 'be', 'do', 'does', 'did', 'have', 'has', 'had'
        }
        meaningful_words = [w for w in query_words if w not in stop_words and len(w) > 1]
        if not meaningful_words:
            return 1.0  # Default to relevant if only stop words were queried

        context_lower = context.lower()
        matches = sum(1 for w in meaningful_words if any(w in term or term in w for term in context_lower.split()))
        if matches > 0:
            return max(0.5, matches / len(meaningful_words))
        
        # If FAISS retrieved chunks and context exists, provide baseline relevance for LLM evaluation
        return 0.3 if len(context) > 50 else 0.0


    def _load_and_index_data_async(self):
        """Load and index data in background thread to prevent blocking startup."""
        try:
            self._load_and_index_data()
            self.initialization_complete = True
        except Exception as e:
            print(f"ERROR during async initialization: {e}")
            self.initialization_complete = True
    def add_pdf(self, pdf_path, owner_id='legacy'):
        """Extracts text from PDF and adds it to the knowledge base."""
        state = self._get_state(owner_id)
        try:
            pdf_reader = PdfReader(pdf_path)
            pdf_text = ""
            
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    pdf_text += text + "\n"
            
            # Better chunking with overlap and minimum size
            pdf_text = pdf_text.strip()
            if not pdf_text:
                return False, "No text found in PDF"
            
            # Split into meaningful chunks (paragraphs first, then by size)
            paragraphs = [p.strip() for p in pdf_text.split('\n\n') if p.strip()]
            new_chunks = []
            
            # Use paragraphs if available, otherwise use sliding window
            if paragraphs and len(paragraphs) > 1:
                # Combine short paragraphs and split long ones
                current_chunk = ""
                for para in paragraphs:
                    if len(current_chunk) + len(para) < 1000:
                        current_chunk += para + " "
                    else:
                        if current_chunk.strip():
                            new_chunks.append(current_chunk.strip())
                        current_chunk = para + " "
                if current_chunk.strip():
                    new_chunks.append(current_chunk.strip())
            else:
                # Fallback: sliding window chunking
                chunk_size = 500
                overlap = 100
                for i in range(0, len(pdf_text), chunk_size - overlap):
                    chunk = pdf_text[i:i + chunk_size].strip()
                    if len(chunk) > 50:  # Minimum chunk size
                        new_chunks.append(chunk)
            
            if not new_chunks:
                return False, "No text found in PDF"
            
            filename = os.path.basename(pdf_path)
            new_embeddings = []
            
            # Generate embeddings for new chunks (optional, non-blocking for registration)
            if self.api_key and self.model_available:
                try:
                    for chunk in new_chunks:
                        try:
                            emb = self._embed_with_fallback(chunk, task_type="retrieval_document")
                            if emb is not None:
                                new_embeddings.append(emb)
                        except Exception as e:
                            print(f"WARN: Chunk embedding failed: {e}")
                except Exception as e:
                    print(f"WARN: Embedding generation skipped for PDF ({e}).")

            # Always add text chunks and register document source
            state['chunks'].extend(new_chunks)
            state['chunk_sources'].extend([filename] * len(new_chunks))
            if new_embeddings and len(new_embeddings) == len(new_chunks):
                state['embeddings'].extend(new_embeddings)
                self._rebuild_index(state)

            if filename not in state['loaded_files']:
                state['loaded_files'].append(filename)

            print(f"PDF '{filename}' added successfully. Total chunks: {len(state['chunks'])}")
            return True, f"Added {len(new_chunks)} chunks from PDF"
        except Exception as e:
            print(f"ERROR: PDF parsing failed: {e}")
            return False, f"Failed to parse PDF: {str(e)}"

    def get_response(self, query: str, mode: str = 'pdf', document: str = None, owner_id='legacy') -> str:
        """Retrieves context from PDFs and generates a response."""
        state = self._get_state(owner_id)
        # Check if any PDFs are loaded or stored in chunk_sources
        pdf_chunk_indices = [
            i for i, src in enumerate(state['chunk_sources'])
            if src != 'asset'
        ]
        
        if not state['loaded_files'] and not pdf_chunk_indices:
            return "❌ Please upload a PDF first to ask questions. Click the upload area above to add a document."

        # Filter by requested document name if specified
        doc_name = os.path.basename(document) if document and document != 'all' else None
        pdf_indices = [
            i for i in pdf_chunk_indices
            if not doc_name or os.path.basename(state['chunk_sources'][i]) == doc_name
        ]

        # Fallback to all non-asset PDF indices if specific doc filter returned empty
        if not pdf_indices:
            pdf_indices = pdf_chunk_indices

        if not pdf_indices:
            return "❌ Please upload a PDF first to ask questions."

        try:
            context = ""
            retrieved_chunks = []
            picked = []

            # Check if query is a summary/meta request
            import re
            query_words = re.findall(r'\w+', query.lower())
            meta_keywords = {'summarize', 'summary', 'summarise', 'summersaize', 'sumarize', 'sumary', 'overview', 'explain', 'concept', 'concepts', 'point', 'points', 'key', 'main'}
            is_meta_query = any(w in meta_keywords for w in query_words)

            # Instantly rank PDF chunks by keyword overlap (<1ms)
            picked = self._rank_chunks_by_keywords(
                query,
                pdf_indices,
                state['chunks'],
            )

            # Attempt optional FAISS vector search if keyword match produced default fallback
            if not is_meta_query and state['index'] and state['chunks'] and len(picked) < 3:
                try:
                    q_emb = None
                    try:
                        q_emb = self._embed_with_fallback(query, task_type="retrieval_query")
                    except Exception:
                        pass
                    
                    if q_emb is not None:
                        q_vec = np.array([q_emb]).astype('float32')
                        k_search = min(len(state['chunks']), max(25, len(pdf_indices)))
                        distances, indices = state['index'].search(q_vec, k=k_search)

                        for idx in indices[0]:
                            if idx >= len(state['chunks']):
                                continue
                            if idx in pdf_indices and idx not in picked:
                                picked.append(idx)
                                if len(picked) >= 6:
                                    break
                except Exception as e:
                    print(f"WARN: FAISS retrieval exception: {e}")

            # Fallback for summary queries or when top-k search picked fewer than 3 chunks
            if len(picked) < 3 and pdf_indices:
                for idx in pdf_indices:
                    if idx not in picked:
                        picked.append(idx)
                        if len(picked) >= 6:
                            break

            if picked:
                retrieved_chunks = [state['chunks'][i] for i in picked]
                context = "\n\n---\n\n".join(retrieved_chunks)

            # If no context found at all
            if not context or not retrieved_chunks:
                return f"❌ I couldn't find relevant information in the uploaded PDF to answer your question: '{query}'\n\nPlease try:\n- Using different keywords\n- Uploading a PDF with relevant content\n- Asking a more specific question"

            # Check relevance score
            relevance_score = self._calculate_relevance_score(query, context)
            print(f"DEBUG: Relevance score: {relevance_score:.2f}")

            # If Gemini API key is unavailable, use local text fallback directly
            if not self.api_key or not self.model_available:
                return self._fallback_response(query, context)

            try:
                prompt = f"""You are a PDF document Q&A assistant. Answer questions ONLY based on the provided document content.

Document Content:
{context}

User Question: {query}

IMPORTANT RULES:
1. Answer ONLY using information from the document above
2. If the document doesn't contain information to answer the question, say "This information is not available in the provided document"
3. Be factual and clear in your response
4. Format your answer as plain text - do NOT use markdown, bold (*), italics, or any special formatting
5. Keep the answer clear, concise, and easy to read"""
                
                gen_res = self._generate_with_fallback(prompt)
                
                response_text = None
                if hasattr(gen_res, 'text'):
                    response_text = gen_res.text
                elif isinstance(gen_res, dict) and 'text' in gen_res:
                    response_text = gen_res['text']
                else:
                    response_text = str(gen_res)
                
                return self._clean_markdown(response_text)
            except Exception as e:
                print(f"WARN: Generation failed ({e}), using local context fallback.")
                return self._fallback_response(query, context)

        except Exception as e:
            error_str = str(e)
            print(f"ERROR processing request: {error_str}")
            if "429" in error_str or "quota" in error_str.lower() or "ResourceExhausted" in error_str:
                return "⚠️ API Rate Limit / Quota Exceeded. Please wait a minute and try again."
            return f"❌ Error: {error_str[:100]}"

    def remove_pdf(self, filename, owner_id='legacy'):
        """Remove a loaded PDF and its embedded chunks from the active knowledge base."""
        state = self._get_state(owner_id)
        filename = os.path.basename(filename)

        if filename in state['loaded_files']:
            state['loaded_files'].remove(filename)

        to_remove = [i for i, src in enumerate(state['chunk_sources']) if src == filename]
        for idx in sorted(to_remove, reverse=True):
            if idx < len(state['chunks']):
                state['chunks'].pop(idx)
            if idx < len(state['embeddings']):
                state['embeddings'].pop(idx)
            if idx < len(state['chunk_sources']):
                state['chunk_sources'].pop(idx)

        self._rebuild_index(state)

        return True, f"Removed PDF: {filename}"

    def get_loaded_files(self, owner_id='legacy'):
        """Returns list of currently loaded PDF files."""
        return list(self._get_state(owner_id)['loaded_files'])

# Flask Application
app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['DATABASE_PATH'] = DATABASE_PATH
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = os.getenv('SESSION_SECRET') or secrets.token_hex(32)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = (
    os.getenv('SESSION_COOKIE_SECURE', 'false').lower() in {'1', 'true', 'yes'}
)
rag = RAGService()


def get_db():
    connection = sqlite3.connect(app.config['DATABASE_PATH'])
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys = ON')
    return connection


@contextmanager
def db_connection():
    connection = get_db()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with db_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(owner_id, filename),
                FOREIGN KEY(owner_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )


def load_existing_documents():
    with db_connection() as connection:
        documents = connection.execute(
            'SELECT owner_id, filename, stored_path FROM documents'
        ).fetchall()

    for document in documents:
        if os.path.isfile(document['stored_path']):
            rag.add_pdf(document['stored_path'], document['owner_id'])
        else:
            print(f"Warning: Stored document is missing: {document['stored_path']}")


def current_user_id():
    return session.get('user_id')


def csrf_token():
    token = session.get('csrf_token')
    if not token:
        token = secrets.token_urlsafe(32)
        session['csrf_token'] = token
    return token


def validate_csrf():
    provided_token = request.headers.get('X-CSRF-Token') or request.form.get('csrf_token')
    return provided_token and secrets.compare_digest(provided_token, session.get('csrf_token', ''))


init_db()
load_existing_documents()


@app.before_request
def require_login():
    public_endpoints = {'login', 'register', 'logout', 'get_csrf_token', 'static'}
    if request.endpoint in public_endpoints or request.endpoint is None:
        return None

    if current_user_id() is None:
        api_endpoints = {'chat', 'upload_file', 'get_loaded_files', 'delete_pdf', 'me'}
        if request.endpoint in api_endpoints or request.method != 'GET':
            return jsonify({"success": False, "message": "Authentication required"}), 401
        return redirect(url_for('login'))
    return None


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        if current_user_id() is not None:
            return redirect(url_for('index'))
        return app.send_static_file('login.html')

    payload = request.get_json(silent=True) or request.form
    if not validate_csrf():
        return jsonify({"success": False, "message": "Invalid security token"}), 403

    username = (payload.get('username') or '').strip().lower()
    password = payload.get('password') or ''
    with db_connection() as connection:
        user = connection.execute(
            'SELECT id, username, password_hash FROM users WHERE username = ?',
            (username,),
        ).fetchone()

    if user is None or not check_password_hash(user['password_hash'], password):
        return jsonify({"success": False, "message": "Invalid username or password"}), 401

    session.clear()
    session['user_id'] = user['id']
    session['username'] = user['username']
    session.permanent = True
    return jsonify({"success": True, "redirect": url_for('index')}), 200


@app.route('/csrf-token', methods=['GET'])
def get_csrf_token():
    return jsonify({"csrf_token": csrf_token()}), 200


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        if current_user_id() is not None:
            return redirect(url_for('index'))
        return app.send_static_file('login.html')

    payload = request.get_json(silent=True) or request.form
    if not validate_csrf():
        return jsonify({"success": False, "message": "Invalid security token"}), 403

    username = (payload.get('username') or '').strip().lower()
    password = payload.get('password') or ''
    if len(username) < 3 or len(username) > 80:
        return jsonify({"success": False, "message": "Username must be 3-80 characters"}), 400
    if len(password) < 8:
        return jsonify({"success": False, "message": "Password must be at least 8 characters"}), 400

    try:
        with db_connection() as connection:
            cursor = connection.execute(
                'INSERT INTO users (username, password_hash) VALUES (?, ?)',
                (username, generate_password_hash(password)),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        return jsonify({"success": False, "message": "Username already exists"}), 409

    session.clear()
    session['user_id'] = user_id
    session['username'] = username
    session.permanent = True
    return jsonify({"success": True, "redirect": url_for('index')}), 201


@app.route('/logout', methods=['POST'])
def logout():
    if not validate_csrf():
        return jsonify({"success": False, "message": "Invalid security token"}), 403
    session.clear()
    return jsonify({"success": True, "redirect": url_for('login')}), 200


@app.route('/')
def index():
    return app.send_static_file('index.html')


@app.route('/me', methods=['GET'])
def me():
    return jsonify({"username": session['username']}), 200


@app.route('/chat', methods=['POST'])
def chat():
    try:
        payload = request.json or {}
        query = payload.get('query', '')
        mode = payload.get('mode', 'pdf')
        document = payload.get('document') or payload.get('context')
        if not query:
            return jsonify({"response": "Please ask a question."})
        response = rag.get_response(
            query,
            mode,
            document=document,
            owner_id=current_user_id(),
        )
        return jsonify({"response": response})
    except TimeoutError as e:
        print(f"ERROR in /chat: {e}")
        return jsonify({"response": "⚠️ The request took too long. This usually means the PDF is being processed. Please try again in a moment."}), 200
    except Exception as e:
        print(f"ERROR in /chat: {e}")
        return jsonify({"response": f"❌ Error: {str(e)}"}), 200

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle PDF file upload."""
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "No file provided"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"success": False, "message": "No file selected"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"success": False, "message": "Only PDF files are allowed"}), 400
    
    try:
        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"success": False, "message": "Invalid file name"}), 400

        owner_id = current_user_id()
        owner_folder = os.path.join(app.config['UPLOAD_FOLDER'], str(owner_id))
        os.makedirs(owner_folder, exist_ok=True)
        filepath = os.path.join(owner_folder, filename)

        with db_connection() as connection:
            existing = connection.execute(
                'SELECT 1 FROM documents WHERE owner_id = ? AND filename = ?',
                (owner_id, filename),
            ).fetchone()
        if existing:
            return jsonify({"success": False, "message": "A document with this name already exists"}), 409

        file.save(filepath)
        
        success, message = rag.add_pdf(filepath, owner_id)
        
        if success:
            try:
                with db_connection() as connection:
                    connection.execute(
                        'INSERT INTO documents (owner_id, filename, stored_path) VALUES (?, ?, ?)',
                        (owner_id, filename, filepath),
                    )
            except Exception:
                rag.remove_pdf(filename, owner_id)
                if os.path.exists(filepath):
                    os.remove(filepath)
                raise
            return jsonify({
                "success": True,
                "message": message,
                "filename": filename,
                "loaded_files": rag.get_loaded_files(owner_id)
            }), 200
        else:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"success": False, "message": message}), 400
    
    except Exception as e:
        print(f"ERROR: File upload failed: {e}")
        return jsonify({"success": False, "message": f"Upload error: {str(e)}"}), 500

@app.route('/loaded-files', methods=['GET'])
def get_loaded_files():
    """Get list of currently loaded PDF files."""
    owner_id = current_user_id()
    return jsonify({"files": rag.get_loaded_files(owner_id)}), 200

@app.route('/delete-pdf', methods=['POST'])
def delete_pdf():
    """Delete a PDF from storage and remove its indexed chunks."""
    payload = request.json or request.form or {}
    filename = payload.get('filename') or payload.get('file')

    if not filename:
        return jsonify({"success": False, "message": "No PDF filename provided"}), 400

    owner_id = current_user_id()
    filename = os.path.basename(filename)
    if filename not in rag.get_loaded_files(owner_id):
        return jsonify({"success": False, "message": f"PDF not found: {filename}"}), 404

    with db_connection() as connection:
        document = connection.execute(
            'SELECT stored_path FROM documents WHERE owner_id = ? AND filename = ?',
            (owner_id, filename),
        ).fetchone()
        if document is None:
            return jsonify({"success": False, "message": f"PDF not found: {filename}"}), 404
        connection.execute(
            'DELETE FROM documents WHERE owner_id = ? AND filename = ?',
            (owner_id, filename),
        )

    success, message = rag.remove_pdf(filename, owner_id)
    if os.path.isfile(document['stored_path']):
        os.remove(document['stored_path'])

    return jsonify({
        "success": success,
        "message": message,
        "loaded_files": rag.get_loaded_files(owner_id)
    }), 200 if success else 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
