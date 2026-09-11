
import logging
import re
import time

from pyp.streampyp.web import Web

def sanitize_path(path):
    return path.replace('/opt/pyp/src/','').replace('/opt/pyp/bin/run/pyp','pyp/pyp_main.py')

# The percentage tqdm writes in front of the bar, eg the 40 of ` 40%|####      | 40/100 [...]`.
# Matched up to the bar's own pipe, so a description that happens to mention a percentage is not
# mistaken for the reading. Unicode fills (`▏`, `█`) and a postfix after `]` are still a bar.
progress_percent = re.compile(r"(\d+)%\|")


def is_progress_bar(msg):
    """Whether this write is a tqdm bar, ascii or unicode, with or without a postfix."""
    return progress_percent.search(msg) is not None

# How often one bar may report to the website, at most. Progress is the highest-frequency thing pyp
# sends and a job array multiplies it by the number of elements, so it is sampled rather than
# mirrored: tqdm writes several times a second per bar.
progress_min_interval_sec = 1.0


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
    """
    Sends a tqdm bar to the website, as well as writing it to the log file.

    Every array element reports its own bar, tagged with the element it came from like any other
    record, since the website shows one element at a time and a reader watching element 7 wants
    element 7's bar. The bar is sampled rather than sent write for write, though, per
    progress_min_interval_sec, so a large array does not spend its bandwidth on progress.

    The log file still gets every write, so nothing is lost from the record of the run.
    """

    def __init__(self):
        self.buffer = ''
        self.web = None
        if Web.exists:
            self.web = Web()
        self.sent_at = None
        self.sent_percent = None

    def write(self, val):
        self.buffer += val

    def flush(self):
        print(self.buffer)
        if self.web is not None and self.is_worth_sending(self.buffer):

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

    def is_worth_sending(self, msg):
        """
        Whether this write says anything the bar on screen isn't already showing.

        Remembers what it let through, so call it exactly once per write.
        """

        # tqdm writes the odd blank line too, which is not a bar at any reading
        if not msg.strip():
            return False

        percent = self.percent_of(msg)
        now = time.monotonic()
        if not self.should_send(now, percent):
            return False

        self.sent_at = now
        self.sent_percent = percent
        return True

    def should_send(self, now, percent):

        # nothing has been sent yet, so there is no bar on screen to be showing anything
        if self.sent_at is None:
            return True

        # a bar that has not moved has nothing to say, however long it has been
        if percent is not None and percent == self.sent_percent:
            return False

        # a finished bar always reports, so one that ends between samples is not left short of the
        # end on screen for as long as the element keeps running
        if percent is not None and percent >= 100:
            return True

        return now - self.sent_at >= progress_min_interval_sec

    def percent_of(self, msg):
        """
        The bar's reading, or None for a write that does not look like a bar at all.
        """
        match = progress_percent.search(msg)
        if match is None:
            return None
        return int(match.group(1))
