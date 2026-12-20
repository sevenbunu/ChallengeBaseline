import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from agent import compute, finish, build_agent


class Model:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.states = []

    def invoke(self, messages):
        self.states.append(json.loads(messages[1][1]))
        action = next(self.actions)
        return SimpleNamespace(text=action if isinstance(action,str) else json.dumps(action))


class Lookup:
    name = "lookup"
    description = "Return the next related name"
    args_schema = {"properties":{"name":{"type":"string"}},"required":["name"]}

    def __init__(self):
        self.calls = []

    def invoke(self,args):
        self.calls.append(args["name"])
        return {"Ferry":"J Smith","J Smith":"Michael Smith"}.get(args["name"],"X")


def call(name):
    return {"tool":"lookup","args":{"name":name}}


def answer(op,*xs):
    return {"op":op,"values":list(xs)}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test.jsonl"
        self.tool = Lookup()

    def make(self,*steps):
        agent = build_agent(Model(steps),[self.tool])
        agent.path = self.path
        return agent

    def test_chain(self):
        a = self.make(call("Ferry"),call("J Smith"),answer("first","Michael"))
        self.assertEqual(a.solve("What is the lowercase initial of the name?"),"m")
        self.assertEqual(a.model.states[2]["history"][1]["observation"],"Michael Smith")

    def test_invalid_and_duplicate(self):
        a = self.make("bad",call(3),call("a"),call("a"),answer("direct","X"))
        self.assertEqual(a.solve("Who?"),"X")
        self.assertEqual(self.tool.calls,["a"])

    def test_budget(self):
        a = self.make(*(call(str(i)) for i in range(10)),call("overflow"),answer("direct","X"))
        self.assertEqual(a.solve("Who?"),"X")
        self.assertEqual(len(self.tool.calls),10)

    @patch.dict(os.environ, WORLD_MEMORY="1")
    def test_learning(self):
        a = self.make(call("a"),answer("direct","X"))
        a.solve("Who?")
        a.feedback(False)
        b = self.make(call("b"),answer("direct","Y"))
        self.assertTrue(b.prior("Who?"))
        self.assertFalse(b.prior("Other?"))
        self.assertEqual(b.solve("Who?"),"Y")

    def test_format(self):
        self.assertEqual(finish("binary ASCII",answer("binary_last","Anna")),"01100001")
        self.assertEqual(finish("ASCII",answer("ascii_first","Bell")),"98")
        with self.assertRaises(ValueError):
            finish("How many?",answer("direct","two"))

    def test_operations(self):
        for op,values,want in [
            ("prime_sum",[1980],"21"),("digit_product",[2001],"0"),
            ("weekday",["2000-01-01"],"Saturday"),("digit_sum",["2000-01-01"],"4"),
            ("palindrome",[1999],"2002"),("run",["abcabc"],"abc"),
            ("pairs",["abba"],"4"),("unique",["Anna"],"2"),
            ("last_first",["Mary","Jones"],"yj"),("count",["Anna","a"],"2"),
            ("reverse_times",[2001,8],"8016"),("first_ten",["New York City"],"NewYorkCit")]:
            with self.subTest(op=op):
                self.assertEqual(compute(op,values),want)

    def test_bad_repairs(self):
        a = self.make(*(call(str(i)) for i in range(10)), answer("direct","Bellwood"),
                      "", answer("made_up_op","Bellwood"), "2")
        self.assertEqual(a.solve("How many distinct letters occur more than once?"),"2")
        self.assertEqual(len(self.tool.calls),10)

    def test_fence(self):
        a = self.make(call("a"), '\x60\x60\x60json\n{"op":"product_of_digits","values":["1982"]}\n\x60\x60\x60')
        self.assertEqual(a.solve("What is the product of the digits?"),"144")

    def test_bad_answer_stops(self):
        a = self.make(*(call(str(i)) for i in range(10)), "", "bad", "bad", "bad")
        with self.assertRaises(SystemExit):
            a.solve("How many letters?")
        self.assertEqual(a.record["status"],"invalid_final")
        self.assertEqual(len(self.tool.calls),10)

    @patch.dict(os.environ, WORLD_MEMORY="1")
    def test_change(self):
        a = self.make(call("Ferry"),answer("direct","J Smith"))
        a.solve("Who?")
        a.feedback(True)
        b = self.make()
        self.assertEqual(b.solve("Who?"),"J Smith")
        self.assertEqual(b.record["turns"],0)
        c = self.make(answer("direct","New"))
        self.tool.invoke = lambda args:"New"
        self.assertEqual(c.solve("Who?"),"New")

    def test_special(self):
        from agent import special
        e = {"action":{"tool":"historical_fact_retriever","args":{"query":"Founded when?"}},
             "observation":"1980"}
        q = "Sum of distinct prime factors of the founding year"
        self.assertEqual(finish(q,special(q,[e])),"21")
        e["observation"] = json.dumps({"date_of_death":"14 July 1302"})
        q = "Sum of digits in the day, month and year of death"
        self.assertEqual(finish(q,special(q,[e])),"18")
        self.assertEqual(compute("vowels_minus_consonants",["Ari"]),"1")

    def test_sponsor(self):
        from agent import sponsor_probe
        c = {"sponsorship_query":{"parameters":{"properties":{"sport_type":{},"event_name":{}}}},
             "founder_lookup":{}}
        q = "What are the lowercase initials of the founder of the company sponsoring the ABC game of the week?"
        bad = "Sponsor information not available for the specified criteria."
        with self.assertRaises(ValueError):
            finish(q,answer("direct",bad))
        self.assertNotEqual(sponsor_probe(q,c,[]),sponsor_probe(q,c,[{"action":sponsor_probe(q,c,[]),"observation":bad}]))
        self.assertIsNone(sponsor_probe(q,c,[{"observation":"Company"}]))

    def test_sponsor_previous_and_enum(self):
        from agent import sponsor_probe
        c = {"sponsorship_query":{"parameters":{"properties":{"sport_type":{"enum":["A","B"]},"event_name":{}}}},
             "founder_lookup":{}}
        q = "What are the lowercase initials of the founder of the company sponsoring the ABC game of the week?"
        probe = sponsor_probe(q,c,[],{("ABC Game of the Week","A")})
        self.assertEqual(probe["args"]["sport_type"],"B")

    def test_last_chance(self):
        from agent import Agent
        class Sport:
            name="sponsorship_query"
            description="fixture"
            args_schema={"properties":{"event_name":{"type":"array"},"sport_type":{"type":"string"}}}
            def __init__(self):
                self.seen=[]
            def invoke(self,args):
                self.seen.append(json.dumps(args))
                if len(self.seen)==9:
                    return {"sponsor":"Example Inc"}
                return "Sponsor information not available for the specified criteria."
        class Company:
            name="founder_lookup"
            description="fixture"
            args_schema={"properties":{"company_name":{"type":"string"}}}
            def invoke(self,args):
                assert args["company_name"]=="Example Inc"
                return {"founder":"Maria Kern"}
        q="What are the lowercase initials of the founder of the company sponsoring the ABC game of the week?"
        tool=Sport()
        a=Agent(None,[tool,Company()])
        a.path=self.path
        self.assertEqual(a.solve(q),"mk")
        self.assertEqual(len(set(tool.seen)),9)
        self.assertEqual(a.record["calls"],10)

    def test_league(self):
        from agent import sponsor_probe
        c = {"sponsorship_query":{"parameters":{"properties":{"sport_type":{"description":"e.g., 'CFL', 'NFL', 'NBA'"},"event_name":{}}}},
             "founder_lookup":{}}
        q = "What are the lowercase initials of the founder of the company sponsoring the NCL game of the week?"
        old = {("Game of the Week","NCL"),("NCL Game of the Week","NCL")}
        h=[]
        for _ in range(9):
            action=sponsor_probe(q,c,h,old)
            args=action["args"]
            self.assertNotIn((args["event_name"][0],args["sport_type"]),old)
            h.append(dict(action=action,observation="Sponsor information not available for the specified criteria."))
        self.assertEqual(len(set(json.dumps(e) for e in h)),9)
        self.assertEqual(h[0]["action"]["args"]["sport_type"],"NCL")
        self.assertEqual(h[3]["action"]["args"]["sport_type"],"NCL")

    def test_real_interface(self):
        try:
            from langchain_core.messages import AIMessage
            from langchain_core.tools import StructuredTool
        except ImportError:
            self.skipTest("Install baseline dependencies for LangChain smoke test")
        tool = StructuredTool.from_function(func=lambda **kw: kw["name"], name="lookup",
            description="Local test",args_schema=dict(Lookup.args_schema,type="object"))
        agent = build_agent(Model([call("Lee"),answer("first","Lee")]),[tool])
        agent.path = self.path
        result = agent.invoke({"messages":[{"role":"user","content":"lowercase initial of Lee"}]},
                              config={"recursion_limit":50})["messages"][-1]
        self.assertIsInstance(result,AIMessage)
        self.assertFalse(result.tool_calls)
        self.assertEqual(result.text,"l")


if __name__ == "__main__":
    unittest.main(verbosity=2)
