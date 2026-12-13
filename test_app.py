import unittest
import os
import sys
import tempfile

# Ensure project directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

TEST_DATABASE = os.path.join(tempfile.gettempdir(), 'rag_chatbot_test.db')
os.environ['DATABASE_PATH'] = TEST_DATABASE

from app import RAGService, app

class TestRAGApplication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.rag = RAGService()
        if os.path.exists(TEST_DATABASE):
            os.remove(TEST_DATABASE)
        from app import init_db
        init_db()

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(TEST_DATABASE):
            os.remove(TEST_DATABASE)

    def setUp(self):
        self.client = app.test_client()

    def register_and_login(self, username, password='password123'):
        token = self.client.get('/csrf-token').get_json()['csrf_token']
        response = self.client.post(
            '/register',
            json={'username': username, 'password': password},
            headers={'X-CSRF-Token': token},
        )
        self.assertIn(response.status_code, (200, 201))
        return response

    def test_relevance_score(self):
        query = "What is Antigravity?"
        context = "Antigravity is an advanced AI coding assistant developed by Google DeepMind."
        score = self.rag._calculate_relevance_score(query, context)
        self.assertGreater(score, 0.0)

        # Test empty query/context
        self.assertEqual(self.rag._calculate_relevance_score("", context), 0.0)
        self.assertEqual(self.rag._calculate_relevance_score(query, ""), 0.0)

    def test_routes_exist(self):
        # Index route
        with self.client.get('/') as res:
            self.assertEqual(res.status_code, 302)

        # Protected API route
        with self.client.get('/loaded-files') as res:
            self.assertEqual(res.status_code, 401)

        self.register_and_login('route-user')
        with self.client.get('/') as res:
            self.assertEqual(res.status_code, 200)
        with self.client.get('/loaded-files') as res:
            self.assertEqual(res.status_code, 200)
            self.assertIn('files', res.get_json())

    def test_chat_without_pdf(self):
        self.register_and_login('chat-user')
        with self.client.post('/chat', json={"query": "Hello"}) as res:
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertIn('response', data)
            # Should prompt to upload PDF
            self.assertTrue('upload' in data['response'].lower() or 'pdf' in data['response'].lower())

    def test_pdf_lifecycle(self):
        # Create a mock/sample PDF for testing
        test_pdf_path = os.path.join(os.path.dirname(__file__), "test_sample.pdf")
        
        # Simple PDF generator using reportlab or minimal PDF bytes if available
        # Or test add_pdf error handling
        success, msg = self.rag.add_pdf("non_existent_file.pdf")
        self.assertFalse(success)

    def test_documents_are_isolated_by_account(self):
        first_client = app.test_client()
        second_client = app.test_client()

        token = first_client.get('/csrf-token').get_json()['csrf_token']
        first_client.post(
            '/register',
            json={'username': 'document-owner', 'password': 'password123'},
            headers={'X-CSRF-Token': token},
        )

        token = second_client.get('/csrf-token').get_json()['csrf_token']
        second_client.post(
            '/register',
            json={'username': 'other-user', 'password': 'password123'},
            headers={'X-CSRF-Token': token},
        )

        pdf_path = os.path.join(os.path.dirname(__file__), 'RAG_Assistant_Project_Documentation.pdf')
        with open(pdf_path, 'rb') as pdf_file:
            upload_response = first_client.post(
                '/upload',
                data={'file': (pdf_file, 'private-document.pdf')},
                content_type='multipart/form-data',
            )
        self.assertEqual(upload_response.status_code, 200)

        first_files = first_client.get('/loaded-files').get_json()['files']
        second_files = second_client.get('/loaded-files').get_json()['files']
        self.assertIn('private-document.pdf', first_files)
        self.assertNotIn('private-document.pdf', second_files)

        delete_response = second_client.post(
            '/delete-pdf',
            json={'filename': 'private-document.pdf'},
        )
        self.assertEqual(delete_response.status_code, 404)

        owner_delete_response = first_client.post(
            '/delete-pdf',
            json={'filename': 'private-document.pdf'},
        )
        self.assertEqual(owner_delete_response.status_code, 200)

if __name__ == '__main__':
    unittest.main()
