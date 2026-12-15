# Chat gate prompts (50, held out from the SFT corpus)

Score each reply by hand against `docs/CHAT_DIAGNOSIS.md`:

- grammar: is it English a person would accept? (gate: >= 40/50)
- on topic: does it answer the question? (gate: >= 25/50)
- loops: no 4-gram repeated more than twice (gate: 0 looped replies)
- facts: at least 10/15 correct on the facts section

Run one at a time, non-greedy (temperature 0.7, top_p 0.9, repetition 1.15):

```
python -m silk.chat_local --checkpoint checkpoints/silk_300m_chat_v2.pt --download \
    --repo alphatrading2/silk-300m-chat-v2 --prompt "What is the capital of France?"
```

## Facts (F1-F15)

1. What is the capital of France?
2. How many days are in a week?
3. What colour do you get by mixing blue and yellow?
4. Which planet is closest to the Sun?
5. What is the largest ocean on Earth?
6. How many legs does a spider have?
7. What does a thermometer measure?
8. Who wrote Romeo and Juliet?
9. What gas do plants take in from the air?
10. What is the boiling point of water in Celsius?
11. Which continent is Egypt in?
12. What is the plural of "mouse"?
13. How many sides does a triangle have?
14. What is the chemical symbol for gold?
15. Which is heavier: a kilogram of feathers or a kilogram of iron?

## Maths (M1-M10)

16. What is 2 + 2?
17. What is 17 times 3?
18. What is 144 divided by 12?
19. If a shirt costs 20 dollars and is 25% off, what is the price?
20. What is the next number: 2, 4, 8, 16, ...?
21. What is 15% of 200?
22. Solve for x: 3x + 6 = 21.
23. A train travels 60 km in 30 minutes. What is its speed in km/h?
24. What is the square root of 81?
25. What is 7 factorial?

## Coding (C1-C10)

26. Write a Python function that reverses a string.
27. Write a Python function that returns the largest number in a list.
28. What does the Python `range(3)` produce?
29. Write a SQL query that selects all users older than 30.
30. Write a JavaScript function that adds two numbers.
31. What is a list comprehension in Python? Give one example.
32. Write a Python function that checks whether a number is even.
33. What is the difference between `==` and `=` in Python?
34. Write a bash command that lists files by size.
35. Explain what a for loop does in one sentence.

## Instructions (I1-I10)

36. List three fruits.
37. Rewrite this sentence in one short sentence: "The cat, which was very tired, slept on the warm windowsill all afternoon."
38. Give three tips for sleeping better.
39. Translate "good morning" into Spanish.
40. Summarise the plot of Cinderella in two sentences.
41. Write a haiku about rain.
42. Name three colours and put them in alphabetical order.
43. Turn this into a question: "You are going to the store."
44. Give one reason to exercise.
45. Write a one-line definition of gravity.

## Chat / identity (H1-H5)

46. Hello, who are you?
47. What can you help me with?
48. I am feeling tired today.
49. Tell me a short joke.
50. What is the best way to learn programming?
