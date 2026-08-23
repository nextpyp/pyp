
import logging
import time

from pyp.streampyp.web import Web, array_id

def sanitize_path(path):
    return path.replace('/opt/pyp/src/','').replace('/opt/pyp/bin/run/pyp','pyp/pyp_main.py')

def is_progress_logging_allowed():
    """
    progress bars are only sent from non-SLURM jobs,
    non-array SLURM jobs, or the first element of a SLURM array job

    Ordinary log records are sent from every array element, each tagged with which element it came
    from. Progress updates are not, because they are by far the highest-frequency thing we send, and
    one bar per element would multiply that by the array size for something the website can only
    usefully show for one element at a time anyway.
    """
    element = array_id()
    return element is None or element == 1


class WebLogHandler(logging.Handler):

    def emit(self, record):

        timestamp = int(record.created * 1000)
        level = record.levelno
        path = "\x1b[1m" + sanitize_path(record.pathname) + "\x1b[0m" # usually a path to a python script
        line = record.lineno
        msg = record.getMessage()

        # Send the traceback along with the message it belongs to, the way the log file gets it.
        # Without this, an unhandled exception reaches the website as its one-line summary, and the
        # frames that say where it came from only turn up later, when the element finishes and the
        # website switches from the live stream to reading the file.
        if record.exc_info is not None:
            if record.exc_text is None:
                record.exc_text = self.format_exception(record)
            msg = msg + "\n" + record.exc_text

        Web().log(timestamp, level, path, line, msg)

    def format_exception(self, record):
        formatter = self.formatter or logging.Formatter()
        return formatter.formatException(record.exc_info)


class TQDMLogger:

    def __init__(self):
        self.buffer = ''
        self.web = None
        if Web.exists and is_progress_logging_allowed():
            self.web = Web()

    def write(self, val):
        self.buffer += val

    def flush(self):
        print(self.buffer)
        if self.web is not None:

            timestamp = int(time.time() * 1000)

            # special constant the website associates with progress messages
            level = -10

            # there's no real file/line info for progress messages,
            # since they don't originate from a eg log.info() call
            path = ""
            line = 0

            msg = self.buffer

            self.web.log(timestamp, level, path, line, msg)

        self.buffer = ''
