import unittest
from tools.check_repository import validate_publication


class PublicationTests(unittest.TestCase):
    def test_bounded_source_and_resolved_public_links_are_accepted(self):
        files={'README.md':b'[usage](docs/use.md)','docs/use.md':b'[source](../app.py)','app.py':b'pass\n'}
        result=validate_publication(files)
        self.assertEqual(result['committed_document_links_checked'],2)
        self.assertEqual(result['bytes'],sum(map(len,files.values())))
        self.assertEqual(result['mutations'],0)

    def test_data_secrets_and_oversized_blobs_fail_without_exposing_credentials(self):
        for name in ('.digalpha/run.json','output/picture.png','.env.local','secret.pem','../escape.py','data/source.csv'):
            with self.subTest(name=name),self.assertRaises(ValueError): validate_publication({name:b'private'})
        credential=b'ghp_'+b'A'*35
        with self.assertRaises(ValueError) as error: validate_publication({'app.py':credential})
        self.assertNotIn(credential.decode(),str(error.exception))
        with self.assertRaises(ValueError): validate_publication({'large.txt':b'0'*(2*1024**2+1)})

    def test_local_research_history_is_explicit_but_broken_public_links_fail(self):
        result=validate_publication({'docs/history.md':b'[local](../.digalpha/run-test.html)'})
        self.assertEqual(result['local_only_report_links'],1)
        for files in ({'README.md':b'[broken](docs/missing.md)'},
                      {'README.md':b'[local](.digalpha/library.html)'},
                      {'README.md':b'one','readme.md':b'two'}):
            with self.assertRaises(ValueError): validate_publication(files)


if __name__=='__main__': unittest.main()
