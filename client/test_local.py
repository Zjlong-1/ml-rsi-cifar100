"""Offline transport tests. No model, SSH connection or API credential is used."""
import io
import json
import unittest
from unittest.mock import patch

import local_agent as app


class LocalRunnerTests(unittest.TestCase):
    def test_isolation_and_transports(self):
        prompt = "仅发送此内容"
        text = '{"action":"exec","cmd":"pwd"}'
        fake = {
            "chat":dict(choices=[dict(message=dict(content=text))],
                        usage=dict(total_tokens=52)),
            "responses":dict(output=[dict(type="message",content=[dict(type="output_text",text=text)])],
                             usage=dict(total_tokens=52)),
            "gemini":dict(candidates=[dict(content=dict(parts=[dict(text=text)]))],
                          usageMetadata=dict(totalTokenCount=52)),
        }
        for adapter, response in fake.items():
            with self.subTest(adapter=adapter):
                calls=[]
                def ask(q=None):
                    if q is None:
                        return dict(model="example-model",calls=0,rounds=0,phase="work")
                    calls.append(q)
                    if q["op"]=="next":
                        return dict(prompt=prompt,ticket=1,max_tokens=8192)
                    return dict(phase="closed",rounds=10,compute_s=0,calls=1,chosen=3)
                with patch("urllib.request.build_opener") as factory:
                    factory.return_value.open.return_value=io.BytesIO(json.dumps(response).encode())
                    app.drive(ask,"blind-id",adapter,"http://127.0.0.1/api/{model}",1,"fixture-key")
                    req=factory.return_value.open.call_args.args[0]
                    body=json.loads(req.data)
                    self.assertIn(prompt,app.json_text(body))
                    self.assertNotIn("blind-id",app.json_text(body))
                    self.assertNotIn("fixture-key",app.json_text(calls))
                    self.assertEqual(calls[1]["reply"],text)
                    self.assertEqual(calls[1]["usage"]["total_tokens"],52)
                    self.assertEqual(calls[1]["ticket"],1)
                    self.assertEqual(calls[0]["adapter"],adapter)

    def test_paths_and_secrets(self):
        with self.assertRaises(ValueError):
            app.ssh_cmd("gate", "a", "not an id")
        with self.assertRaises(ValueError):
            app.endpoint("http://public.invalid/api","x")
        with patch.dict("os.environ",{"RSI_API_KEY":"sample","RSI_URL":"url"}):
            self.assertNotIn("RSI_API_KEY",app.ssh_env())
            self.assertNotIn("RSI_URL",app.ssh_env())


if __name__=="__main__":
    unittest.main()
