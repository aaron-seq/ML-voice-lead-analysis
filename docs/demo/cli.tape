# Records docs/images/cli.gif. Run from the repository root after `make setup`:
#   vhs docs/demo/cli.tape
Output docs/images/cli.gif

Set Shell "bash"
Set FontSize 15
Set Width 1080
Set Height 860
Set Padding 16
Set TypingSpeed 35ms
Set Theme "GitHub Dark"

Hide
Type "cd backend && export PATH=$PWD/.venv/bin:$PATH PS1='$ ' && clear"
Enter
Sleep 1s
Show

Type "python -m app.cli.main analyse ../examples/transcripts/northwind-discovery.txt"
Sleep 400ms
Enter
Sleep 6s
