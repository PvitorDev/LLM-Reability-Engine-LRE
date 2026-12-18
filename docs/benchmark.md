# Benchmark demonstration

Run the local example with:

```powershell
python examples\benchmark_simulated.py
```

The script uses a fake in-process adapter and marks the report
`"source": "simulated"`. Its token counts and assertion outcome describe only that
simulation. The reported duration is local harness runtime, not provider latency.
The demonstration makes no network requests and does not compare real model
performance.

Estimated cost is `null` unless a pricing profile is supplied. Prices are not
embedded in the example. An optional JSON file must contain a complete, versioned
`ModelProfile` for provider `simulated` and model `simulated-demo`, including
`pricing_version`, both rates, and `expected_latency_ms`. Supply it with
`--pricing-profile <path>`. The rate values must come from the operator's selected
price source; the example does not validate or endorse market prices.

Loop detection and context preservation are reported as not measured: this
demonstration exercises the benchmark/evaluation reporting path, not those product
behaviors. Real provider benchmarks require an explicitly configured provider,
versioned pricing, and operator authorization before execution. Real and simulated
datasets/results are kept separate by the evaluation and benchmark contracts.
