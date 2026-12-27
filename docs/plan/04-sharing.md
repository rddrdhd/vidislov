# Step 04: Sharing with friends

**Goal:** friends open a link on a phone or laptop and use the Live and Training tabs.

**Needs:** step 03, including consent and deletion.

## Build

- `.\scripts\lab.ps1 -Share`, which starts the lab with a temporary Gradio link. Without the flag it
  stays local.
- A login, required whenever sharing is on. The password comes from `.env`; add the variable to
  `.env.example`. Refuse to share if it is missing.
- While shared, friends cannot change the model for everyone, see other people's recordings, or
  delete data.
- A clear message when several people use it at once and must wait.
- A short Czech guide for friends: how to open it, allow the microphone, and record well.

Left open by step 03:

- The Training tab lists all nicknames, lets anyone record as any of them, shows everyone's counts and
  lets a new speaker choose the split. Friends should see only themselves.
- The choice of compared models is per page. Different choices make grades hard to compare and force
  models to be loaded again, so fix it for friends.
- The tab is in English, except the consent.
- The consent text says nobody else has access. It needs a new version that mentions Gradio's servers.

## Know before sharing

- The app runs on the user's computer, which must stay on. All processing happens there.
- Audio passes through Gradio's servers on the way. Gradio says it does not store it. The consent
  text must mention this.
- Links expire after a week. Check the current limit in the Gradio docs.
- Gradio's login is basic, and needs third-party cookies, which Safari blocks by default. Friends
  with iPhones may need another browser setting or device.
- Browsers allow the microphone only over HTTPS or on localhost, so a plain `http://192.168...`
  address on home Wi-Fi will not work.

If the link proves unreliable, look at alternatives (a private network such as Tailscale, or a hosted
server) and let the user choose. Hosting moves the recordings to someone else's computer, so the
consent text would have to change.

## Done when

- One friend on another network has logged in and saved a phrase from a phone
- A wrong password is refused, and sharing without a password does not start
- One person's recordings are not reachable by another, including by direct file URL
