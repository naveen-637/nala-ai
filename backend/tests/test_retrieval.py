import unittest
from app.retrieval import retrieve,respond,features
from app.dataset import load_corpus
from fastapi.testclient import TestClient
from app.main import app
class RetrievalTests(unittest.TestCase):
    def test_tamil_marks(self): self.assertTrue(features('தமிழ்'))
    def test_english(self): self.assertEqual(retrieve('PM-KISAN institutional landholders exclusions')[0][1]['scheme_id'],'in-pmkisan')
    def test_tamil(self): self.assertEqual(retrieve('புதுமைப் பெண் மாதம் நிதியுதவி')[0][1]['scheme_id'],'tn-pudhumai-penn')
    def test_cross_language_output(self):
        r=respond('PM-KISAN eligible farmer family annual instalments','ta');self.assertEqual(r['status'],'retrieved_evidence');self.assertTrue(r['citations']);self.assertTrue(any('\u0b80'<=c<='\u0bff' for c in r['answer']))
    def test_citation_integrity(self):
        r=respond('PM-KISAN eligible farmer family annual instalments','en');rows={e['evidence_id']:e for e in load_corpus()[2]};self.assertEqual(r['citations'],[rows[x]['source_url'] for x in r['evidence_ids']])
    def test_personal(self): self.assertEqual(respond('When will my PM-KISAN payment arrive?','en')['status'],'insufficient_evidence')
    def test_unknown(self): self.assertEqual(respond('zzzzzzzz','en')['citations'],[])
    def test_api(self): self.assertEqual(TestClient(app).post('/api/chat',json={'question':'PM-KISAN eligible farmer family annual instalments'}).json()['status'],'retrieved_evidence')
