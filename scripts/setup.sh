DIR="../.env"

if [ -d "$DIR" ]; then
    echo "Virtual environment already set up. Starting virtual environment now..."
else
    echo "Virtual environment not found. Setting up virtual environment now..."
    python -m venv "$DIR"
fi

"$DIR"/\Scripts/\activate.bat