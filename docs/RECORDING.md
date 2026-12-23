# Record the demo with your own voice

The build never opens a microphone. This part is for the owner.

1. Put on headphones. Without them the agent hears itself.
2. List your sound devices: `./vl -m sounddevice`
3. Start your screen and sound recorder.
4. Run `./vl -m p16_agent live --headphones`. Add `--input` and `--output` to pick devices.
5. Say your lines. Speak normally and wait for the agent.

| Agent | You |
|---|---|
| Locksmith line. What's happened? | Hi, I'm locked out, it's a car. |
| Asks for the address | I'm at 92 Cinder Lane. |
| Asks what kind of key | It's a standard key. |
| Gives a price of 75 dollars | **Talk over it:** Wait, sorry, it's a chip key. |
| Gives a price of 140 dollars | Okay, that works. Thank you. |
| Says goodbye | |

6. Show the waterfall: `./vl -m p16_agent waterfall --names test_final`

Say on the recording that the prices and the address are invented. Use only your own voice.

On a real microphone the start of the wait is the detector's estimate, not the exact last sample. So don't compare these times with the ones in the README.
