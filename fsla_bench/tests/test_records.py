"""A peer failure leaves independent observations available."""
import unittest

from fsla_bench.results import comparable, side_of, unmeasured


def member(owner: str, status: str) -> dict:
    return {"owner": owner, "status": status, "cell": "c", "id": "m"}


def session(*members: dict, ok: bool = True) -> dict:
    return {"ok": ok, "semantics": {"protocol": "independent/v1"}, "summary": {"members": list(members)}}


class Comparisons(unittest.TestCase):
    """An independently measured configuration remains available when every peer failed."""

    def test_a_member_stands_on_its_bundle_or_the_reference(self):
        self.assertEqual(side_of("@candidate//:projected_prefill_stateless_c"), "@candidate")
        self.assertEqual(side_of("@baseline//:projected_prefill_stateless_c"), "@baseline")
        self.assertEqual(side_of("//measure:flash.FA4,kv=4.qkv-L65536-dv64-h16"), "reference")

    def test_references_remain_available_when_the_fsla_side_failed(self):
        failed = session(member("@candidate//:a", "failed"), member("@candidate//:b", "failed"),
                         member("@baseline//:a", "failed"), member("//measure:flash.x", "ok"),
                         member("//measure:flash.y", "ok"))
        self.assertEqual(unmeasured(failed), ["@baseline", "@candidate"])
        self.assertEqual(comparable([failed]), [failed])
        #: its reference rows are standalone rows: the session's members stay in its record
        reference = [m["status"] for m in failed["summary"]["members"] if side_of(m["owner"]) == "reference"]
        self.assertEqual(reference, ["ok", "ok"])

    def test_a_session_is_a_comparison_where_each_side_measured_a_member(self):
        some = session(member("@candidate//:a", "failed"), member("@candidate//:b", "ok"), member("@baseline//:a", "ok"),
                       member("//measure:flash.x", "ok"))
        self.assertEqual(unmeasured(some), [])
        self.assertEqual(comparable([some]), [some])
        self.assertEqual(comparable([dict(some, semantics={})]), [])

    def test_one_side_can_supply_an_independent_observation(self):
        candidate = session(member("@candidate//:a", "ok"), member("//measure:linear.x", "failed"))
        reference = session(member("//measure:linear.x", "ok"))
        self.assertEqual(unmeasured(candidate), ["reference"])
        self.assertEqual(comparable([candidate, reference]), [candidate, reference])
        self.assertEqual(comparable([session(), session(member("@candidate//:a", "failed"))]), [])
        self.assertEqual(comparable([session(member("@candidate//:a", "ok"), ok=False)]), [])


if __name__ == "__main__":
    unittest.main()
