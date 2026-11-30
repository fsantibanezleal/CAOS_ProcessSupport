# ProcessSupport documentation

ProcessSupport is an independent numerical library for physical observations, their support and their availability. It is a reusable engine rather than a dataset, a controller or a promise of plant accuracy.

- [Public API and error contract](api.md): exact arguments, numerical results, serialization and refused states.
- [Architecture and design](design/SDD.md): responsibilities, numerical invariants and requirement-to-test evidence.
- [Physical and statistical operators](operators/operators.md): definitions, dimensional conventions, assumptions and worked calculations.
- [Transport-response estimation](design/support-transport.md): the reviewed objective, alternating solver, identification, uncertainty and comparison protocol.
- [Independent generator recipe](design/transport-generator.json): explicitly authored synthetic evidence and evaluation-only truth.
- [Using your own data](guides/guides.md): source identities, units, supports, releases and a reproducible installation.
- [Framework adapters](frameworks/frameworks.md): real SciPy and PyKrige calls and numerical limitations.

The library contains no authentic source data or pretrained mining model. Applications remain responsible for admitting source licenses, constructing leakage-safe tasks and executing their full comparative studies.

