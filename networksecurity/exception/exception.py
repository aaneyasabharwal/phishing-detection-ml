import sys
from networksecurity.logging import logger

class NetworkSecurityException(Exception):
    def __init__(self,error_message,error_details:sys=sys):
        super().__init__(str(error_message))
        self.error_message = error_message

        # Prefer the traceback of the exception being handled; fall back to the
        # wrapped error's own traceback; otherwise (raised outside an except
        # block) record the caller's location instead of crashing.
        _,_,exc_tb = error_details.exc_info()
        if exc_tb is None and isinstance(error_message, BaseException):
            exc_tb = error_message.__traceback__
        if exc_tb is not None:
            while exc_tb.tb_next is not None:
                exc_tb = exc_tb.tb_next
            self.lineno=exc_tb.tb_lineno
            self.file_name=exc_tb.tb_frame.f_code.co_filename
        else:
            frame = sys._getframe(1)
            self.lineno=frame.f_lineno
            self.file_name=frame.f_code.co_filename

    def __str__(self):
        return "Error occured in python script name [{0}] line number [{1}] error message [{2}]".format(
        self.file_name, self.lineno, str(self.error_message))

if __name__=='__main__':
    try:
        logger.logging.info("Enter the try block")
        a=1/0
        print("This will not be printed",a)
    except Exception as e:
           raise NetworkSecurityException(e,sys)
