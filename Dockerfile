# Dockerfile for TP4 - Refactored Structure
# Use a slim Python image as a base
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Create a non-root user to run the application
RUN useradd -m -u 1000 appuser

# Copy the requirements file first to leverage Docker layer caching
COPY --chown=appuser:appuser requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project structure into the container
# This includes `src`, `exercises`, `config`, and `main.py`
COPY --chown=appuser:appuser . .

# Grant ownership of the entire directory to the non-root user
RUN chown -R appuser:appuser /app

# Switch to the non-root user
USER appuser

# Set the default command to run the U-Net exercise via the main entrypoint.
# This can be overridden at runtime, e.g., docker run <image> python main.py conv3d
CMD ["python", "main.py", "unet"]