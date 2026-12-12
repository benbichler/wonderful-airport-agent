# Design notes

## Idea

Expansion pays off where demand is outgrowing an airport's capacity. The agent finds those
airports and explains why. **Every number and ranking is computed in tested Python code.** The
LLM understands the question, picks the right lookup and explains the result, and the evals
check its answers for numbers that aren't in the data.

## Architecture

```
┌─────────────────────────────────────────────┐
│  Chat UI (Streamlit) · text or voice         │
└──────────────────────┬──────────────────────┘
                       │ question
┌──────────────────────▼──────────────────────┐
│  Agent · LLM (gpt-oss-120b on Groq)          │
│  understands the question, picks tools,      │
│  writes the answer                           │
└──────────────────────┬──────────────────────┘
                       │ tool calls / JSON results
┌──────────────────────▼──────────────────────┐
│  Tools · rank, profile, compare, busiest,    │
│  route mix, unmet demand, live status        │
└──────────────────────┬──────────────────────┘
                       │
┌──────────────────────▼──────────────────────┐
│  Scoring · opportunity score, spill model,   │
│  route mix (pure Python, unit tested)        │
└──────────────────────┬──────────────────────┘
                       │
┌──────────────────────▼──────────────────────┐
│  Data · BTS T-100 routes · BTS delays ·      │
│  FAA live status · airport list              │
│  cached locally, refreshed monthly           │
└─────────────────────────────────────────────┘
```

## Data

I used AI to research which public sources could answer these questions: the BTS and DOT
open-data portals (data.bts.gov, data.transportation.gov), API marketplaces like RapidAPI
(AeroDataBox), flight APIs (OpenSky, aviationstack, FlightAware), and Kaggle. Kaggle's airline
datasets turned out to be static copies of the same BTS data that stop years ago, so I went to
the source. Only BTS has passengers, seats, routes and cargo for every US airport, up to date
and free:

- **BTS T-100**: passengers, seats, flights and distance per route per month. Downloaded
  automatically, since the route-level data has no REST API.
- **BTS On-Time Performance**: delays by cause and taxi times.
- **FAA status API**: live delays, shown as context only.
- **OurAirports**: names, cities, states.

Data runs to September 2026 and refreshes itself monthly. 2019 is the pre-COVID baseline.
Real data is messy: Palm Beach changed its code from PBI to DJT in 2026 and BTS reports it under
both, so the code merges renamed airports.

## Scoring

Each airport gets a 0-100 score from five parts:

| Part | Weight | Measures |
|---|---|---|
| Capacity pressure | 35% | How full planes are, and how much bigger they are than in 2019 |
| Demand growth | 25% | Passenger growth since 2019 and in the last year |
| Congestion | 15% | Traffic delays and taxi time, which may point to an infrastructure bottleneck |
| Size fit | 15% | Full marks for 1M-15M passengers: room to grow, not already at the limit |
| Weather resilience | 10% | Severe-weather disruption, which expansion can't fix |

Each part is built from percentiles against the ~150 US airports with 500k+ passengers a year.
An average of percentiles isn't a percentile itself, so the code also returns each airport's
real percentile and national rank: Portland, ME scores 73.1 points, which is 8th of 149 (95th
percentile). Airports that barely existed in 2019 aren't compared to 2019, and a part with no
delay data counts as average; the answer says so in both cases.

The weights and the preference for 1M-15M passenger airports are investment preferences, not
facts: they describe a fund looking for mid-size airports with room to grow. The size range
itself is fixed, but the weights can be changed in the chat, down to ignoring size completely.

**Sensitivity.** Asking "what if growth were 60% of the score?" reruns the Python. In New
England, Portland stays first, New Haven moves from 4th to 2nd and Hartford drops out of the top
five. Portland ranks first mostly because airlines fly 30% bigger planes there than in 2019,
while growth last year was flat, so the agent names that as its main risk.

Two more calculations: **route mix** (long-haul share, passenger and cargo separately) and
**unmet demand**, the airline spill model. It estimates passengers turned away from full
flights, as a range because it depends on how much daily demand varies. The range is a
sensitivity to that assumption, not a confidence interval, and turned-away passengers aren't
all lost trips: some fly another day or from another airport.

## Where AI is used

| AI | Code |
|---|---|
| Understands the question (English or Hebrew) | Every number, ranking and model |
| Chooses tools and arguments | Resolves "LA" to LAX, asks when "Portland" could be ME or OR |
| Explains the result | Makes sure key facts reach the answer |
| Voice to text (Whisper) | Data downloads and refresh |

An eval set of 25 questions checks the agent automatically, including that every number in an
answer appears in the data. It caught real mistakes, e.g. "23% of JFK flights are over 4,000
miles" when the real figure is 10.4%. The first run passed 15/22; each failure became a fix.

## Trade-offs

- Monthly data hides daily peaks, so load factors understate the busiest flights.
- No free data on gates or runway capacity, so pressure is inferred from load factors and delays.
- Percentile scores are relative: they rank airports against each other, not against a target.
- Groq's free tier (8k tokens/minute) forced compact tool outputs and short chat history.

## Scope

US airports only. The score shows where demand presses on capacity; it doesn't cover
construction cost, regulation or deal availability.
