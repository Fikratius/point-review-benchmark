import unittest

from recording import Stop, widget, check_target, public_media, ChannelPost, canonical_redirect


class ReaderTests(unittest.TestCase):
    def test_only_same_recording_can_redirect(self):
        url=widget('-5_4')
        self.assertIn('vk.ru',canonical_redirect(url,url.replace('vkvideo.ru','vk.ru')))
        for invalid in ['https://vk.ru/login','/challenge.html',widget('-5_3'),
                        'https://other.invalid/video_ext.php?oid=-5&id=4',url+'&next=other']:
            with self.assertRaises(Stop):
                canonical_redirect(url,invalid)

    def test_exact_post(self):
        parser = ChannelPost('example/1')
        parser.feed('<div data-post="example/2"><video src="https://cdn2.telesco.pe/other"></video></div>')
        with self.assertRaises(Stop):
            parser.video()
        parser.feed('<div data-post="example/1"><video src="https://cdn2.telesco.pe/one"></video></div>')
        self.assertEqual(parser.video(), 'https://cdn2.telesco.pe/one')
        parser.feed('<div data-post="example/1"><video src="https://cdn2.telesco.pe/two"></video></div>')
        with self.assertRaises(Stop):
            parser.video()

    def test_public_format(self):
        for invalid in ('','a/b','1_2&private=1'):
            with self.assertRaises(Stop):
                widget(invalid)
        self.assertIn('oid=-5&id=4',widget('-5_4'))
        sample = '{"url360":"https://demo.vkvideo.ru/test.mp4"}'
        self.assertTrue(public_media(sample).endswith('test.mp4'))
        with self.assertRaises(Stop):
            public_media('challenge.html '+sample)
        with self.assertRaises(Stop):
            public_media('<form action="/captcha">'+sample+'</form>')
        self.assertIn('demo.vkvideo.ru', public_media('<script src="captcha-support.js"></script>'+sample))

    def test_boundaries(self):
        with self.assertRaises(Stop):
            public_media('<h1>Проверка</h1><video src="https://demo.vkvideo.ru/test.mp4">')
        self.assertIn('demo.vkvideo.ru', public_media('<video src="https://demo.vkvideo.ru/test.mp4">'))
        for url in ('http://vkvideo.ru/v','https://127.0.0.1/v',
                    'https://vkvideo.ru.example.org/','https://example.org@vkvideo.ru/v'):
            with self.assertRaises(Stop):
                check_target(url)
        with self.assertRaises(Stop):
            public_media('<html>no media</html>')
