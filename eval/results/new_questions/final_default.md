| Run | Questions | Overall right | Fully correct | Points stated | Says something wrong | Declined an answerable question | Declined an out-of-scope question | Citation leads to the evidence |
|---|---|---|---|---|---|---|---|---|
| test2.default.current.gpt-oss-120b | 160 | 63.1% | 55.3% | 49.7% | 9.8% | 22.7% | 100.0% | 65.4% |
| test2.hosted.current.gpt-oss-120b.k8 | 160 | 77.5% | 75.0% | 67.8% | 8.3% | 2.3% | 89.3% | 86.0% |

test2.default.current.gpt-oss-120b: 1 answers give the office a wrong name, 1 mention "the passages"
test2.hosted.current.gpt-oss-120b.k8: 6 answers give the office a wrong name, 0 mention "the passages"

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, overall right: +14.4% [+6.2%, +22.5%], by topic [+5.2%, +23.4%], only new 35, only old 12, p 0.001

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, fully correct: +19.7% [+10.6%, +28.8%], by topic [+9.3%, +30.4%], only new 35, only old 9, p 0.000

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, points stated: +18.1% [+10.8%, +25.3%], by topic [+10.2%, +26.2%]

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, says something wrong: -1.5% [-8.3%, +4.5%], by topic [-7.1%, +3.9%], only new 8, only old 10, p 0.815

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, declined an answerable question: -20.5% [-28.0%, -12.9%], by topic [-28.6%, -12.7%], only new 2, only old 29, p 0.000

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, declined an out-of-scope question: -10.7% [-21.4%, +0.0%], by topic [-25.0%, +0.0%], only new 0, only old 3, p 0.250

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, fully correct when a question asks one thing: +20.2% [+10.1%, +30.3%], by topic [+9.0%, +32.1%], only new 22, only old 4, p 0.001

test2.hosted.current.gpt-oss-120b.k8 minus test2.default.current.gpt-oss-120b, fully correct when a question asks several things: +18.6% [+0.0%, +37.2%], by topic [-2.2%, +38.6%], only new 13, only old 5, p 0.096
